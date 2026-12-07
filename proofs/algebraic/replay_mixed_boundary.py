"""Exact three-lag limit and physical Hopf certificates for Project 002."""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
TRACK = Path(__file__).resolve().parent
sys.path.insert(0, str(TRACK.parents[1] / "search" / "numerical"))

import sympy as sp

from certify_hopf import certify, iv
from lab_utils import write_manifest

Q = sp.Rational
R, Z, EPS = sp.symbols("r z epsilon", real=True)
SEXTIC = (16384*R**6 - 8192*R**5 - 36864*R**4 + 28992*R**3
          + 16772*R**2 - 20469*R + 4048)


def must(test, description):
    if not test:
        raise ArithmeticError(description)


def branch_equation(x, y2, r=R):
    return sp.factor(2 * (1 + r) * (r - x) - y2)


def passive_three_lag():
    denominator = (1 + Z)**3
    x = (3*Z - 1) / denominator
    y2 = Z*(3 - Z)**2 / denominator**2
    poly = sp.cancel(denominator**2 * branch_equation(x, y2))
    res = sp.resultant(poly, sp.diff(poly, Z), Z)
    must(sp.expand(res - 23887872*R**2*(1+R)**4*SEXTIC) == 0, "Discriminant identity")
    must(sp.Poly(SEXTIC, R).is_irreducible, "Minimal polynomial irreducibility")
    p = sp.Poly(SEXTIC, R)
    lo, hi = Q(7, 25), Q(3, 5)
    must(p.count_roots(lo, hi) == 1, "Unique eligible discriminant root")
    interval = p.refine_root(lo, hi, eps=Q(1, 10**32))
    must(poly.subs({R: lo, Z: Q(19, 25)}) < 0, "Feasible lower witness")
    must(sp.factor(poly.subs(Z, 0)) == 2*(R+1)**2, "First endpoint")
    must(sp.expand(poly.subs(Z, 3) - 1024*(R+1)*(8*R-1)) == 0, "Last endpoint")
    must(sp.expand(denominator-4*(3*Z-1) - (Z-1)**2*(Z+5)) == 0, "x <= 1/4")
    solution = sp.nsolve([poly, sp.diff(poly, Z)], (R, Z), (.285, .76), prec=50)

    # Keep the three equal lags and add the small fourth catalytic lag.
    x_e = (x + EPS * Z * (3-Z)/denominator) / (1 + EPS**2*Z)
    y_e2 = Z*((3-Z)/denominator - EPS*x)**2 / (1 + EPS**2*Z)**2
    eq_e = branch_equation(x_e, y_e2)
    derivative = -sp.diff(eq_e, EPS).subs(EPS, 0) / sp.diff(eq_e, R).subs(EPS, 0)
    at_max = {R: solution[0], Z: solution[1]}
    finite = {}
    for large_ratio, lag, rf in ((1000, Q(873, 1000), Q(2849, 10000)),
                                 (20, Q(87, 100), Q(59, 200))):
        at_finite = {R: rf, Z: lag**2, EPS: Q(1, large_ratio)}
        x_value = x_e.subs(at_finite)
        must(x_value < rf and eq_e.subs(at_finite) < 0, "Fourth-lag rational feasibility")
        finite[str(large_ratio)] = {
            "rf": str(rf), "equal_lag": str(lag), "x": str(x_value),
            "parabola_margin_numerator": str(-eq_e.subs(at_finite)),
        }
    return {"polynomial": str(SEXTIC), "isolating_interval": list(map(str, interval)),
            "approx_r_and_tau_squared": [str(value) for value in solution],
            "equal_lag_first_order_shift": str(derivative.subs(at_max).evalf(35)),
            "finite_ratio_exact_witnesses": finite}


def passive_finite_witness(large_ratio, small_ratio, d, s):
    factor = (1+sp.I*d/large_ratio)*(1+sp.I*d)*(1+sp.I*s)**2
    target = sp.expand_complex(-1/factor)
    x, y = map(sp.cancel, target.as_real_imag())
    margin = -branch_equation(x, y*y, small_ratio)
    must(y > 0 and x < small_ratio and margin > 0, "Strict passive finite-ratio feasibility")
    must(large_ratio*small_ratio > 1, "Witness should lie strictly above the hyperbola")
    return {"rho_K": str(large_ratio), "rho_F": str(small_ratio), "d_K": str(d),
            "s_K_equals_t_K": str(s), "parabola_margin_numerator": str(margin)}


def exact_gain_bounds():
    """Replay constants and polynomial inequalities of the phase exclusions."""
    delta = 1-Q(91,100)**2
    b = Q(91,100)-delta/2
    must((1+3*delta)/4 < (3*b/4)**2, "Phosphatase eta-square cutoff")
    must(1-Q(9,2)*delta > 0, "Phosphatase real part")
    must((1-Q(9,2)*delta+b)**2 > 3*(1-b*b), "Phosphatase imaginary sign")
    must(1-Q(7,2)*Q(19,81) > 0, "Kinase real part")
    must(Q(35,54)**2 > Q(19,56), "Kinase imaginary sign")
    must(Q(1,8)*(1+Q(1,8))**2 > Q(4,27), "Saturated phosphatase derivative")
    a, d, s, alpha, beta = sp.symbols("a d s alpha beta", positive=True)
    p = 1-alpha*a*s+sp.I*(a+s)
    direction = sp.expand(p*(1+sp.I*beta*d))
    tangent = sp.expand((1+R)*sp.re(direction)+(d+(1+R)*s)*sp.im(direction))
    tangent = sp.cancel(R*tangent.subs(a,d/R))
    lower_tangent = R*(1+R)*(1+s*s)+d*R*s-d*d*s*(d+(1+R)*s)
    must(sp.expand(tangent.subs({alpha:1,beta:1})-lower_tangent) == 0, "Exact tangent bound")
    y2 = Z*(3-Z)**2/(1+Z)**6
    derivative = -3*(Z-3)*(Z**2-6*Z+1)/(1+Z)**7
    must(sp.cancel(sp.diff(y2,Z)-derivative) == 0, "Three-lag ordinate monotonicity")
    ordinate_max = Q(17,64)+3*sp.sqrt(2)/16
    must(sp.simplify(y2.subs(Z,3-2*sp.sqrt(2))-ordinate_max) == 0, "Three-lag ordinate maximum")
    must(ordinate_max < Q(8,15), "First ordinate bound")
    must(Q(1,2)+Q(21,46)**2 > Q(512,729), "First refinement radius")
    must(y2.subs(Z,Q(1,8)) < Q(51,100), "Second ordinate bound")
    must(Q(1,2)+Q(49,102)**2 > Q(729,1000), "Second refinement radius")
    must(y2.subs(Z,Q(1,9)) < Q(1,2), "Final ordinate bound")
    return {"uniform_mixed_exclusion": {"rho_K_min": "2", "rho_F_min": "91/100"},
            "eventual_mixed_exclusion": {"rho_F_min": "1/2"},
            "passive_detachment_upper_witness": passive_finite_witness(
                Q("2.8357"), Q("0.35265"), Q("0.9168"), Q("0.69713"))}


def restricted_detachment():
    """Isolate the first hyperbola crossing of the passive kinase branch."""
    a, z = sp.symbols("a z")  # a=1/rho_K and z=d_K**2 on this branch
    m = 1+a*a+2*a*a*z
    n = (1+a)*(1+a*z)
    real = (1-a*z)*(n*n-m*m*z)-2*(1+a)*m*n*z
    imag_over_d = (1+a)*(n*n-m*m*z)+2*m*n*(1-a*z)
    norm = (1+a*a*z)*(1+z)*(n*n+m*m*z)**2
    constraint = 2*(1+a)*(a*norm+real*n*n)*norm-z*imag_over_d**2*n**4
    factor, = [f for f, _ in sp.factor_list(constraint)[1] if sp.degree(f,z) > 1]
    resultant = sp.resultant(factor, sp.diff(factor,z),z)
    pieces = [sp.Poly(f,a) for f, _ in sp.factor_list(resultant)[1]]

    # No passive intersection when rho_K<=5/2, by the universal four-lag bound.
    norm4 = (1+z)**4
    cap4 = sp.Poly(2*(1+Q(2,5))*(Q(2,5)*norm4-(6*z-z*z-1))*norm4-16*z*(1-z)**2,z)
    must(cap4.TC() > 0 and cap4.count_roots(0,1) == 0, "Four-lag bound below 2/5")

    left, right = Q("2.8356"), Q("2.8357")
    below = sp.Poly(constraint.subs(a,1/left),z)
    must(below.TC() > 0 and below.count_roots(0,sp.oo) == 0, "Passive branch below hyperbola at left")
    passive_finite_witness(right,Q("0.35265"),Q("0.9168"),Q("0.69713"))
    must(sum(piece.count_roots(1/left,Q(2,5)) for piece in pieces) == 1,
         "At most one earlier contact, so the branch cannot cross and recross")
    candidates = [piece for piece in pieces if piece.count_roots(1/right,1/left)]
    must(len(candidates) == 1 and candidates[0].count_roots(1/right,1/left) == 1,
         "Unique restricted detachment factor")
    p = candidates[0]
    lo, hi = p.refine_root(1/right,1/left,eps=Q(1,10**26))
    return {"degree": p.degree(), "reciprocal_minimal_polynomial": str(p.as_expr()),
            "reciprocal_isolator": [str(lo),str(hi)], "rho_K_isolator": [str(1/hi),str(1/lo)],
            "rho_K_decimal": str((2/(lo+hi)).evalf(24))}


def separation():
    result = {}
    for b, bracket in ((0, (5, 10)), (1, (10, 20))):
        def path(t):
            return [10, Q(1, 100), 1, 1, t, Q(1, 100)], [b]*4, [1, 7, 7, 1]
        result[str(b)] = certify(path, bracket)
    return result


def near_asymptote():
    """Replay rational positive-rate witnesses near the large-ratio numerical tip."""
    result = {}
    for b, bracket in (("0", (2500, 5000)), ("0.00001", (5000, 10000))):
        def path(t):
            h = [Q("0.205"), Q("0.205"), Q("1.275"), Q("0.000001"), Q("0.000001"), t]
            c = [Q("205"), Q("0.205"), Q("0.2849"), 1]
            return h, [Q(b)]*4, c
        result[b] = certify(path, bracket)
    return result


def near_detachment():
    result = {}
    for b in ("0", "0.00000001"):
        def path(t):
            c2 = Q("0.1966241")
            h = [Q("0.25858158")]*2 + [Q("1.35265"), Q("0.00000001"), Q("0.00000001"), t]
            return h, [Q(b)]*4, [Q("2.8357")*c2, c2, Q("0.35265"), 1]
        result[b] = certify(path, (100000, 1000000))
    return result


def main():
    iv.dps = 80
    output = {"three_lag": passive_three_lag(), "exact_gain_bounds": exact_gain_bounds(),
              "restricted_detachment": restricted_detachment(),
              "separation": separation(), "near_asymptote": near_asymptote(),
              "near_detachment": near_detachment()}
    path = TRACK / "MIXED_BOUNDARY_CERTIFICATES.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    write_manifest(TRACK / "candidates" / "mixed-boundary-certificate",
                   project="002-cyclic-dual-phosphorylation-hopf", track="algebraic",
                   command="OPENBLAS_NUM_THREADS=4 python3 " + sys.argv[0],
                   seed=None, summary={"certificate": str(path), "separation_cases": len(output["separation"]),
                                       "large_ratio_cases": len(output["near_asymptote"]),
                                       "detachment_cases": len(output["near_detachment"])})
    print(json.dumps({**output["three_lag"],
                      "separation_l1": {key: row["l1_interval"] for key, row in output["separation"].items()}},
                     indent=2))


if __name__ == "__main__":
    main()
