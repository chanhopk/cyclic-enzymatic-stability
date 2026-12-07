"""Exact rational Sturm and interval normal-form replay of the pilot witnesses."""
from __future__ import annotations

import argparse
import json

import sympy as sp
from mpmath import iv

from verify_hopf import CONSERVATION, LIFT, bilinear, flux_charpoly, flux_state, hopf_cases, hurwitz_matrix
from verify_hopf import jacobian, ray_path, reduced_jacobian, rhs

T, Z = sp.symbols("t z")


def exact_model(path):
    h, b, c = path(T)
    state, a = flux_state(list(map(sp.sympify, h)), b, list(map(sp.sympify, c)))
    full = jacobian(state, a, b, c, sp.Matrix).applyfunc(sp.cancel)
    reduced = reduced_jacobian(full, sp.Matrix).applyfunc(sp.cancel)
    if any(sp.cancel(value) != 0 for value in rhs(state, a, b, c)):
        raise ArithmeticError("Symbolic equilibrium residual")
    lift = sp.Matrix(LIFT.tolist())
    conservation = sp.Matrix(CONSERVATION.tolist())
    if (any(sp.cancel(value) != 0 for value in conservation * full)
            or any(sp.cancel(value) != 0 for value in full * lift - lift * reduced)):
        raise ArithmeticError("Symbolic stoichiometric reduction failed")
    return state, a, reduced


def check(condition, message):
    if not condition:
        raise ArithmeticError(message)


def interval_rational(value):
    numerator, denominator = sp.Rational(value).as_numer_denom()
    return iv.mpf(int(numerator)) / int(denominator)


def interval_polynomial(expression, point):
    coeff = sp.Poly(expression, T).all_coeffs()
    result = interval_rational(coeff[0])
    for coefficient in coeff[1:]:
        result = result * point + interval_rational(coefficient)
    return result


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def solve_interval(matrix, rhs_values):
    """Complex interval elimination with pivots whose enclosures exclude zero."""
    rows = [list(row) + [value] for row, value in zip(matrix, rhs_values, strict=True)]
    n = len(rows)
    for i in range(n):
        pivot = max(range(i, n), key=lambda r: float(abs(rows[r][i]).a))
        rows[i], rows[pivot] = rows[pivot], rows[i]
        if not abs(rows[i][i]).a > 0:
            raise ArithmeticError("Interval Gaussian elimination pivot contains zero")
        for j in range(i + 1, n):
            multiplier = rows[j][i] / rows[i][i]
            for k in range(i + 1, n + 1):
                rows[j][k] -= multiplier * rows[i][k]
    result = [0] * n
    for i in reversed(range(n)):
        result[i] = (rows[i][-1] - dot(rows[i][i + 1:n], result[i + 1:])) / rows[i][i]
    return result


def shifted(matrix, diagonal, sign=1):
    return [[sign * entry + (diagonal if i == j else 0) for j, entry in enumerate(row)]
            for i, row in enumerate(matrix)]


def nullvector(shifted_matrix, index):
    remaining = [j for j in range(len(shifted_matrix)) if j != index]
    square = [[shifted_matrix[i][j] for j in remaining] for i in remaining]
    rhs_values = [-shifted_matrix[i][index] for i in remaining]
    result = solve_interval(square, rhs_values)
    result.insert(index, iv.mpc(1))
    return result


def interval_l1(matrix, a, omega):
    imaginary = iv.mpc(0, omega)
    critical = shifted(matrix, -imaginary)
    q = nullvector(critical, 0)
    dual = nullvector(list(zip(*critical)), 0)
    inner = dot(dual, q)
    check(abs(inner).a > 0, "Left/right normalization contains zero")
    qw = [iv.mpc(value.real, -value.imag) for value in q]

    def hessian(u, w):
        # Use the same analytic reaction Hessian as the physical verifier.
        return bilinear(a, iv.matrix(u), iv.matrix(w), iv.matrix)

    bqq = hessian(q, q)
    bqw = hessian(q, qw)
    h20 = solve_interval(shifted(matrix, 2 * imaginary, -1), bqq)
    h11 = solve_interval(matrix, bqw)
    cubic = hessian(qw, h20) - 2 * hessian(q, h11)
    qnorm_squared = sum(abs(entry) ** 2 for entry in q)
    return (dot(dual, cubic) / inner).real / (2 * omega * qnorm_squared)


def certify(path, bracket):
    state, a, matrix = exact_model(path)
    p = matrix.charpoly(Z).as_poly()
    coeff = p.all_coeffs()
    h, b, c = (list(map(sp.sympify, group)) for group in path(T))
    check(all(sp.cancel(a - b) == 0 for a, b in zip(coeff, flux_charpoly(h, b, c), strict=True)),
          "Structured and direct characteristic polynomials disagree")
    minors = [sp.Poly(hurwitz_matrix(coeff, j, sp.Matrix).det(method="domain-ge"), T)
              for j in range(1, 7)]
    left, right = map(sp.Rational, bracket)
    h6 = minors[-1]
    check(h6.count_roots(left, right) == 1, "Bracket must have exactly one real H6 root")
    check(h6.eval(left) > 0 > h6.eval(right), "Wrong exact H6 endpoint signs")
    factors = [(factor, power) for factor, power in h6.factor_list()[1]
               if factor.count_roots(left, right) == 1]
    check(len(factors) == 1 and factors[0][1] == 1, "H6 root must be simple")
    factor = factors[0][0].clear_denoms()[1].primitive()[1]
    low, high = factor.refine_root(left, right, eps=sp.Rational(1, 10**34))
    check(low < high and factor.count_roots(low, high) == 1, "Incorrect isolating interval")
    box = iv.mpf([interval_rational(low).a, interval_rational(high).b])

    def enclose(expression):
        return interval_polynomial(expression, box)

    for expression in [*state, *a]:
        numerator, denominator = sp.fraction(sp.cancel(expression))
        check((enclose(numerator) / enclose(denominator)).a > 0, "Positive equilibrium or rates failed")
    check(all(enclose(value).a > 0 for value in coeff[1:]), "Coefficient positivity failed")
    check(all(enclose(minor.as_expr()).a > 0 for minor in minors[:-1]), "Hurwitz positivity failed")

    # Frequency squared from the degree-two Routh row. Check p(i*omega) = 0 by
    # exact polynomial remainders modulo the isolated algebraic factor.
    numerator = sp.Poly(coeff[-1], T) * minors[3]
    denominator = minors[4]
    n, d = numerator.rem(factor), denominator.rem(factor)
    for terms in ((-1, coeff[2], -coeff[4], coeff[6]),
                  (-coeff[1], coeff[3], -coeff[5], coeff[7])):
        remainder = sum(sp.Poly(term, T) * n**(3 - k) * d**k for k, term in enumerate(terms))
        check(remainder.rem(factor).is_zero, "Imaginary-root identity failed")
    omega_sq = enclose(numerator.as_expr()) / enclose(denominator.as_expr())
    check(omega_sq.a > 0, "Frequency must be positive")
    omega = iv.sqrt(omega_sq)

    # Quotient p/(z^2+omega^2), checked Hurwitz with interval determinants.
    quotient = [iv.mpf(1), enclose(coeff[1])]
    for k in range(2, 6):
        quotient.append(enclose(coeff[k]) - omega_sq * quotient[k - 2])
    for j in range(1, 6):
        rows = hurwitz_matrix(quotient, j, lambda entries: entries)
        # Laplace pivots are unnecessary here and interval det is supplied by mpmath.
        check(iv.det(iv.matrix(rows)).a > 0, "Complementary quintic is not certified Hurwitz")

    root = iv.mpc(0, omega)
    p_t = iv.polyval([enclose(sp.diff(value, T)) for value in coeff], root)
    p_z = iv.polyval([(7 - k) * enclose(value) for k, value in enumerate(coeff[:-1])], root)
    check(abs(p_z).a > 0, "Imaginary root simplicity failed")
    slope = (-p_t / p_z).real
    check(slope.a > 0, "Transversality positivity failed")
    l1 = interval_l1([[enclose(matrix[i, j]) for j in range(7)] for i in range(7)],
                     list(map(enclose, a)), omega)
    check(l1.b < 0, "Supercriticality sign failed")

    rational_state = [sp.cancel(value.subs(T, right)) for value in map(sp.sympify, state)]
    rational_a = [sp.cancel(value.subs(T, right)) for value in map(sp.sympify, a)]
    return {
        "primitive_h6_factor": str(factor.as_expr()),
        "isolating_interval": list(map(str, (low, high))),
        "omega_interval": str(omega),
        "transversality_interval": str(slope),
        "l1_interval": str(l1),
        "rational_unstable_endpoint": {
            "t": str(right), "state": list(map(str, rational_state)), "a": list(map(str, rational_a)),
            "h6": str(h6.eval(right)),
        },
    }


def positive_real_example():
    """Validate two positive real eigenvalues with a7>0 on the published ray."""
    _, _, reduced = exact_model(hopf_cases()["published"][0])
    polynomial = reduced.subs(T, 1000).charpoly(Z).as_poly()
    check(polynomial.TC() > 0 and polynomial.count_roots(0, sp.oo) == 2,
          "Exact positive real spectrum check failed")
    return {
        "t": 1000, "characteristic_polynomial": str(polynomial.as_expr()),
        "a7": str(polynomial.TC()),
        "positive_isolating_intervals": [
            [str(low), str(high)] for (low, high), _ in polynomial.intervals(eps=sp.Rational(1, 10**10))
            if low > 0
        ],
    }


def certify_ray(unbinding):
    """Exact simple H6 crossing for every catalytic product ratio at least one."""
    x, y = sp.symbols("x y")

    def path(t):
        return ray_path(t, unbinding, 20 + x)

    _, _, matrix = exact_model(path)
    coeff = matrix.charpoly(Z).as_poly().all_coeffs()
    h, b, c = (list(map(sp.sympify, group)) for group in path(T))
    check(all(sp.cancel(a - b) == 0 for a, b in zip(coeff, flux_charpoly(h, b, c), strict=True)),
          "Ray characteristic polynomial does not match the physical Jacobian")
    signs = {}
    for order in range(1, 7):
        value = hurwitz_matrix(coeff, order, sp.Matrix).det(method="domain-ge")
        numerator, denominator = sp.fraction(sp.cancel(value))
        check(all(c > 0 for c in sp.Poly(denominator, x, T).coeffs()), "Ray denominator sign")
        polynomial = sp.Poly(numerator, T)
        degree = polynomial.degree()
        # Map y>0 bijectively to 3<t<10, then discard the positive denominator.
        transformed = sp.Poly(sum(a * (3 + 10 * y)**(degree - k) * (1 + y)**k
                                  for k, a in enumerate(polynomial.all_coeffs())), y)
        row = []
        for entry in transformed.all_coeffs():
            coefficients = sp.Poly(entry, x).all_coeffs()
            if all(c >= 0 for c in coefficients) and coefficients[-1] > 0:
                row.append("+")
            elif all(c <= 0 for c in coefficients) and coefficients[-1] < 0:
                row.append("-")
            else:
                row.append("?")
        if order < 6:
            check(set(row) == {"+"}, "Ray leading Hurwitz minor sign")
        else:
            expected = ("---?+++" if unbinding == 0 else "-++++++")
            check("".join(row) == expected, "Ray Descartes sign pattern")
        signs[str(order)] = "".join(row)
    return {"unbinding": unbinding, "descending_numerator_signs": signs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = hopf_cases()
    parser.add_argument("--case", choices=[*cases, "all"], default="all")
    args = parser.parse_args()
    iv.dps = 65
    selection = cases if args.case == "all" else {args.case: cases[args.case]}
    result = {name: certify(path, bracket) for name, (path, bracket) in selection.items()}
    result["positive_real_example"] = positive_real_example()
    if args.case == "all":
        result["exact_ray"] = [certify_ray(unbinding) for unbinding in (0, 1)]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
