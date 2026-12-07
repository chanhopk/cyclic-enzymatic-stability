"""Independent mass-action model and Hopf replay for Project 002.

Species: S00, S10, S11, S01, K, F, C1, C2, C3, C4.
Reduced physical coordinates: S00, S10, S11, C1, C2, C3, C4.
"""
from __future__ import annotations

import argparse
import json

import mpmath as mp
import numpy as np
from scipy.optimize import linear_sum_assignment

ENZYME = (4, 4, 5, 5)
PARTNER = (1, 0, 3, 2)
KEEP = (0, 1, 2, 6, 7, 8, 9)
CONSERVATION = np.array([
    [1, 1, 1, 1, 0, 0, 1, 1, 1, 1],
    [0, 0, 0, 0, 1, 0, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 1, 0, 0, 1, 1],
])
LIFT = np.zeros((10, 7), dtype=int)
LIFT[list(KEEP)] = np.eye(7, dtype=int)
LIFT[[3, 4, 5]] = -CONSERVATION[:, list(KEEP)]
PROJECT = np.eye(10, dtype=int)[list(KEEP)]

BIND = np.zeros((10, 4), dtype=int)
CAT = np.zeros((10, 4), dtype=int)
for index, enzyme in enumerate(ENZYME):
    BIND[[index, enzyme, index + 6], index] = (-1, -1, 1)
    CAT[[(index + 1) % 4, enzyme, index + 6], index] = (1, 1, -1)


def flux_state(h, b, c, v=1):
    """Build equilibrium and binding rates from six reciprocal concentrations."""
    state = [1 / value for value in h] + [v / value for value in c]
    a = [(b[i] + c[i]) * v / c[i] * h[i] * h[e] for i, e in enumerate(ENZYME)]
    return state, a


def rhs(state, a, b, c):
    """Evaluate the ten ODEs by summing independent reaction fluxes."""
    binding = [a[i] * state[i] * state[e] - b[i] * state[i + 6]
               for i, e in enumerate(ENZYME)]
    catalysis = [c[i] * state[i + 6] for i in range(4)]
    return [sum(int(BIND[j, i]) * binding[i] + int(CAT[j, i]) * catalysis[i]
                for i in range(4)) for j in range(10)]


def jacobian(state, a, b, c, matrix=np.array):
    """Full Jacobian with analytic entries, usable with exact scalar arithmetic."""
    entries = [[0] * 10 for _ in range(10)]
    for i, e in enumerate(ENZYME):
        for j in range(10):
            bind = int(BIND[j, i])
            entries[j][i] += bind * a[i] * state[e]
            entries[j][e] += bind * a[i] * state[i]
            entries[j][i + 6] += int(CAT[j, i]) * c[i] - bind * b[i]
    return matrix(entries)


def reduced_jacobian(full, matrix=np.array):
    """The derivative in affine concentration coordinates at fixed totals."""
    if matrix is np.array:
        return PROJECT @ full @ LIFT
    return matrix(PROJECT.tolist()) * full * matrix(LIFT.tolist())


def bilinear(a, u, w, matrix=np.array):
    """Exact directional Hessian of the reduced ODE, extended complex linearly."""
    if matrix is np.array:
        u, w = LIFT @ u, LIFT @ w
    else:
        lift = matrix(LIFT.tolist())
        u, w = lift * u, lift * w
    flux = [a[i] * (u[i] * w[e] + w[i] * u[e]) for i, e in enumerate(ENZYME)]
    return matrix([sum(int(BIND[j, i]) * flux[i] for i in range(4)) for j in KEEP])


def spectrum_check(full, reduced):
    """Match all ten full eigenvalues to the seven eigenvalues and three zeros."""
    actual = np.linalg.eigvals(full)
    expected = np.r_[np.linalg.eigvals(reduced), np.zeros(3)]
    rows, columns = linear_sum_assignment(abs(expected[:, None] - actual))
    matched = np.empty_like(actual)
    matched[rows] = actual[columns]
    error = abs(expected - matched)
    scale = max(1, np.linalg.norm(full, np.inf))
    # Includes nonzero structural identities as well as the numerical eigensolver.
    return {
        "max_conservation_eigenvalue": float(max(abs(matched[-3:]))),
        "max_reduced_spectrum_mismatch": float(max(error[:7])),
        "scaled_spectrum_mismatch": float(max(error) / scale),
        "scaled_conservation_residual": float(np.linalg.norm(CONSERVATION @ full, np.inf) / scale),
        "scaled_invariance_residual": float(np.linalg.norm(full @ LIFT - LIFT @ reduced, np.inf) / scale),
    }


def charpoly_mp(matrix):
    """Monic characteristic coefficients by Faddeev–LeVerrier."""
    identity = mp.eye(matrix.rows)
    product = identity
    coeff = [mp.mpf(1)]
    for k in range(1, matrix.rows + 1):
        product = matrix * product
        coeff.append(-sum(product[j, j] for j in range(matrix.rows)) / k)
        product += coeff[-1] * identity
    return coeff


def convolve(left, right):
    coefficients = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            coefficients[i + j] += a * b
    return coefficients


def flux_charpoly(h, b, c):
    """Structured characteristic polynomial at flux one, in descending order.

    Eliminating the substrate-plus-complex perturbations gives a four-by-four
    polynomial eigenvalue problem in catalytic flux perturbations. Its constant
    term vanishes because the elimination used four substrate coordinates.
    """
    mass = [(b[i] + c[i]) * h[i] for i in range(4)]
    u = [1 / c[i] + (1 + h[e] / c[i]) / h[i] for i, e in enumerate(ENZYME)]
    v = [h[e] / (h[i] * c[PARTNER[i]]) for i, e in enumerate(ENZYME)]
    local = [[1, u[i], 1 / mass[i]] for i in range(4)]
    pairs = []
    for i in (0, 2):
        pair = convolve(local[i], local[i + 1])
        pair[1] += v[i]
        # Combine u_i*u_j - v_i*v_j as a sum of positive terms.
        j = i + 1
        free_i, free_j = 1 / c[i] + 1 / h[i], 1 / c[j] + 1 / h[j]
        pair[2] = local[i][2] + local[j][2] + free_i * u[j] + (h[ENZYME[i]] / (h[i] * c[i])) * free_j
        pairs.append(pair)
    coefficients = convolve(*pairs)
    coefficients[1] += v[1] + v[3]
    coefficients[2] -= v[1] * v[3]
    mass_product = mass[0] * mass[1] * mass[2] * mass[3]
    return [1] + [mass_product * value for value in reversed(coefficients[1:8])]


def hurwitz_matrix(coeff, size, matrix=mp.matrix):
    return matrix([[coeff[k] if 0 <= (k := 2 * j - i + 1) < len(coeff) else 0
                    for j in range(size)] for i in range(size)])


def hurwitz_mp(coeff):
    return [mp.det(hurwitz_matrix(coeff, k)) for k in range(2, 7)]


def normalized_h6(coeff, h6):
    """Time-scale invariant H6 divided by its diagonal monomial a1...a6."""
    return h6 / mp.fprod(abs(value) for value in coeff[1:7])


def mp_number(value):
    """Read stored decimal or rational text at working precision."""
    return value if isinstance(value, mp.mpf) else mp.mpf(str(value))


def mp_model(h, b, c, v=1):
    h, b, c = ([mp_number(value) for value in group] for group in (h, b, c))
    state, a = flux_state(h, b, c, mp_number(v))
    full = jacobian(state, a, b, c, mp.matrix)
    return state, a, full, reduced_jacobian(full, mp.matrix)


def mp_point(h, b, c, digits=70):
    """Check a sampled equilibrium without rounding the stored parameters to binary64."""
    with mp.workdps(digits):
        state, a, _, reduced = mp_model(h, b, c)
        params = [[mp_number(value) for value in values] for values in (h, b, c)]
        coeff = flux_charpoly(*params)
        minors = hurwitz_mp(coeff)
        roots = sorted(mp.eig(reduced, left=False, right=False), key=mp.re, reverse=True)
        root_product = mp.fprod(-root for root in roots)
        if abs(root_product / coeff[-1] - 1) > mp.mpf('1e-35'):
            raise ArithmeticError('High-precision eigenvalues fail the constant-coefficient check')
        orlando = mp.fprod(-(root + other) for i, root in enumerate(roots) for other in roots[:i])
        if abs(orlando - minors[-1]) > mp.mpf('1e-28') * max(1, abs(orlando)):
            raise ArithmeticError('High-precision H6 and Orlando product disagree')
        return numbers({
            "state": state, "a": a, "coeff": coeff[1:], "hurwitz": minors,
            "normalized_h6": normalized_h6(coeff, minors[-1]), "eigenvalues": roots,
            "spectral_abscissa": mp.re(roots[0]),
        }, digits - 10)


def lyapunov(reduced, a, omega):
    """Kuznetsov's l1 with unit Euclidean right eigenvector in physical coordinates."""
    roots, left, right = mp.eig(reduced, left=True, right=True)
    index = min(range(7), key=lambda j: abs(roots[j] - 1j * omega))
    q = right[:, index]
    q /= mp.norm(q)
    # mp.eig stores the conjugate transpose of the left vector in this row.
    dual = left[index, :]
    dual /= (dual * q)[0]
    qw = q.conjugate()
    bqq = bilinear(a, q, q, mp.matrix)
    bqw = bilinear(a, q, qw, mp.matrix)
    h20 = mp.lu_solve(2j * omega * mp.eye(7) - reduced, bqq)
    h11 = mp.lu_solve(reduced, bqw)
    # The mass-action field is quadratic: the cubic directional derivative is zero.
    cubic = bilinear(a, qw, h20, mp.matrix) - 2 * bilinear(a, q, h11, mp.matrix)
    return mp.re((dual * cubic)[0]) / (2 * omega), q, dual, roots


def hopf_replay(path, bracket, digits=80):
    """Refine a sign-changing H6 bracket for a smooth flux-equilibrium path."""
    with mp.workdps(digits):
        def model(mu):
            return mp_model(*path(mu))

        def determinant(mu):
            coeff = charpoly_mp(model(mu)[3])
            return normalized_h6(coeff, hurwitz_mp(coeff)[-1])

        low, high = map(mp_number, bracket)
        signs = [determinant(low), determinant(high)]
        if signs[0] * signs[1] >= 0:
            raise ValueError("The bracket must contain a strict H6 sign change")
        mu = mp.findroot(determinant, (low, high), solver="anderson",
                         tol=mp.power(10, 10 - digits))
        if not low < mu < high or abs(determinant(mu)) > mp.power(10, 15 - digits):
            raise ArithmeticError("Hopf root refinement failed")
        state, a, full, reduced = model(mu)
        coeff = charpoly_mp(reduced)
        minors = hurwitz_mp(coeff)
        roots = mp.eig(reduced, left=False, right=False)
        critical = min((root for root in roots if mp.im(root) > 0), key=lambda z: abs(mp.re(z)))
        omega = mp.im(critical)
        others = sorted(roots, key=lambda z: min(abs(z - critical), abs(z - critical.conjugate())))[2:]
        if (abs(mp.re(critical)) > mp.power(10, 15 - digits)
                or any(mp.re(root) >= 0 for root in others)
                or any(value <= 0 for value in [*coeff[1:], *minors[:-1]])):
            raise ArithmeticError("H6 root failed the complementary spectrum or Hurwitz checks")
        l1, q, dual, _ = lyapunov(reduced, a, omega)
        jacobian_derivative = mp.matrix(7, 7)
        for i in range(7):
            for j in range(7):
                jacobian_derivative[i, j] = mp.diff(lambda t: model(t)[3][i, j], mu)
        slope = (dual * jacobian_derivative * q)[0]
        poly_slope = -mp.diff(lambda t: mp.polyval(charpoly_mp(model(t)[3]), critical), mu)
        poly_slope /= mp.polyval([(7 - k) * value for k, value in enumerate(coeff[:-1])], critical)
        if abs(slope - poly_slope) > mp.power(10, 15 - digits) * max(1, abs(slope)):
            raise ArithmeticError("Transversality formulas disagree")

        h, b, c, *flux = path(mu)
        residual = rhs(state, a, b, c)
        double = spectrum_check(np.array(full.tolist(), dtype=float), np.array(reduced.tolist(), dtype=float))
        if double["scaled_spectrum_mismatch"] > 100 * np.finfo(float).eps:
            raise ArithmeticError("Ten- and seven-dimensional spectra disagree")
        return numbers({
            "parameter": mu, "bracket": [low, high], "bracket_normalized_h6": signs,
            "h": list(h), "b": list(b), "c": list(c), "flux": flux[0] if flux else 1,
            "state": state, "a": a, "coeff": coeff[1:], "hurwitz": minors,
            "normalized_h6": normalized_h6(coeff, minors[-1]),
            "omega": omega, "critical_real_part": mp.re(critical), "complementary_eigenvalues": others,
            "real_transversality": mp.re(slope), "l1": l1,
            "max_ode_residual": max(map(abs, residual)), "double_check": double,
        }, digits - 15)


def numbers(value, digits):
    """Serialize high-precision real and complex data as decimal strings."""
    if isinstance(value, dict):
        return {key: numbers(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [numbers(item, digits) for item in value]
    if isinstance(value, mp.mpc):
        return {"real": mp.nstr(value.real, digits), "imag": mp.nstr(value.imag, digits)}
    if isinstance(value, mp.mpf):
        return mp.nstr(value, digits)
    return value


def published_path(t, unbinding=0):
    """Conradi–Mincheva §3.3, cycle order mapped to PROBLEM.md."""
    return [t, 1, t, 1, t, t], [unbinding] * 4, [1, 1, 1, 2]


def asymmetric_path(t, unbinding, catalytic_ratio):
    tenth = (1 + 0 * t) / 10
    return [1, 1, 10, tenth, tenth, t], [unbinding] * 4, [20, 1, catalytic_ratio, 20]


def ray_path(t, unbinding, first_catalytic_rate):
    h, b, c = asymmetric_path(t, unbinding, 1)
    c[0] = first_catalytic_rate
    return h, b, c


def hopf_cases():
    return {
        "published": (published_path, (14, 16)),
        "irreversible_eq": (lambda t: asymmetric_path(t, 0, 1), (3, 10)),
        "irreversible_gt": (lambda t: asymmetric_path(t, 0, 2), (10, 25)),
        "reversible_eq": (lambda t: asymmetric_path(t, 1, 1), (3, 10)),
        "reversible_gt": (lambda t: asymmetric_path(t, 1, 2), (25, 50)),
        "reversible_ratio_100": (lambda t: ray_path(t, 1, 2000), (5, 10)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--digits", type=int, default=80)
    cases = hopf_cases()
    parser.add_argument("--case", choices=[*cases, "all"], default="published")
    args = parser.parse_args()
    selected = cases if args.case == "all" else {args.case: cases[args.case]}
    report = {name: hopf_replay(path, bracket, args.digits) for name, (path, bracket) in selected.items()}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
