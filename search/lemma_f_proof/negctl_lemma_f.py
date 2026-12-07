"""Negative controls and sharpness verification for Lemma F.

1. Dropping |X_F| < 1 (inf_mod) MUST fail in RegII, RegIII_F1, RegIII_F2, and an explicit
   counterexample with Im(Y_F) > 0, Phi_r(Y_F) < r (and |X_F| > 1) is exhibited.
2. Tightening Phi_r(Y_F) >= r + 1e-4 MUST fail in RegIII_F1 and RegIII_F2 near the
   saturated parabola tangency (d = (1+r)*s, tau -> 0, kap -> 0), and an explicit
   in-domain witness with |X_F| < 1, Im(Y_F) > 0, 0 < Phi_r(Y_F) - r < 1e-5 is exhibited.
"""
import sys
from pathlib import Path
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(PROJ / "search" / "finite_R_proof"))
sys.path.insert(0, str(PROJ / "search" / "finite_R_detachment"))
sys.path.insert(0, str(HERE))

import bnb
from lemmas import d, s, t, al, be, rs
from fchart import arm_X
from prove_lemma_f import build_expressions, clear, eta, u, v, tau, kap, dl

rlo, rhi = sp.Rational(1, 3), sp.Integer(1)
ex = build_expressions(b0=False)

print("=== Negative Control 1: Drop |X_F| < 1 (inf_mod) ===")
for jname, exprs, vs, tys, rngs in [
    ("RegII_no_mod",
     [("H", clear(ex["H"].subs(t, v * s), (v,))), ("M_new", clear(ex["M_new"].subs(t, v * s), (v,))), ("inf_Nim", clear(ex["Nim"].subs(t, v * s), (v,)))],
     (d, s, v, eta, al, be, rs), ("o0", "o0", "o0", "c", "u", "u", "u"), [(0, 1)] * 4 + [(0, 1), (0, 1), (rlo, rhi)]),
    ("RegIII_F1_no_mod",
     [("H", clear(ex["Hk"].subs(d, (1 + rs) * s + dl))), ("inf_YI", clear(ex["inf_YIk"].subs(d, (1 + rs) * s + dl)))],
     (dl, s, tau, kap, al, be, rs), ("u", "o0", "o0", "c", "u", "u", "u"), [(0, 1)] * 4 + [(0, 1), (0, 1), (rlo, rhi)]),
    ("RegIII_F2_no_mod",
     [("H", clear(ex["Hk"].subs(s, (d + dl) / (1 + rs)))), ("inf_YI", clear(ex["inf_YIk"].subs(s, (d + dl) / (1 + rs))))],
     (d, dl, tau, kap, al, be, rs), ("o0", "u", "o0", "c", "u", "u", "u"), [(0, 1), (0, 2), (0, 1), (0, 1), (0, 1), (0, 1), (rlo, rhi)]),
]:
    polys = [bnb.Poly(expr, vs, tys, rngs, nm) for nm, expr in exprs]
    n_, _, fail_ = bnb.bnb(polys, tys, rngs, maxboxes=5000, verbose=False)
    print(f"  {jname}: boxes={n_}, fail={len(fail_)} (must be > 0)")
    assert len(fail_) > 0

X_ce, _, _ = arm_X(0.5876, 6.0013, 6.8755, 233.6169, 0.6691, 0.6862, 0.6900)
Y_ce = -X_ce
phi_ce = Y_ce.real + Y_ce.imag ** 2 / (2 * (1 + 0.5876)) - 0.5876
print(f"  Explicit counterexample (outside |X_F|<1): |X_F|={abs(X_ce):.4f} > 1, Im(Y_F)={Y_ce.imag:.4f} > 0, Phi_r-r={phi_ce:.4f} < 0")
assert abs(X_ce) > 1 and Y_ce.imag > 0 and phi_ce < 0

print("\n=== Negative Control 2: Sharpness (Phi_r(Y_F) - r >= 1e-4 must FAIL) ===")
eps_shift = sp.Rational(1, 10000)
denom2 = kap ** 2 * tau ** 2 + 1
for jname, exprs, vs, tys, rngs in [
    ("RegIII_F1_shifted",
     [
         ("H_shifted", sp.expand(clear(ex["Hk"].subs(d, (1 + rs) * s + dl)) - eps_shift * 2 * (1 + rs) * rs ** 2 * denom2 ** 2)),
         ("inf_YI", clear(ex["inf_YIk"].subs(d, (1 + rs) * s + dl))),
         ("inf_mod", clear(ex["modk"].subs(d, (1 + rs) * s + dl))),
     ],
     (dl, s, tau, kap, al, be, rs), ("u", "o0", "o0", "c", "u", "u", "u"), [(0, 1)] * 4 + [(0, 1), (0, 1), (rlo, rhi)]),
    ("RegIII_F2_shifted",
     [
         ("H_shifted", sp.expand(clear(ex["Hk"].subs(s, (d + dl) / (1 + rs))) - eps_shift * 2 * (1 + rs) * rs ** 2 * (1 + rs) ** 2 * denom2 ** 2)),
         ("inf_YI", clear(ex["inf_YIk"].subs(s, (d + dl) / (1 + rs)))),
         ("inf_mod", clear(ex["modk"].subs(s, (d + dl) / (1 + rs)))),
     ],
     (d, dl, tau, kap, al, be, rs), ("o0", "u", "o0", "c", "u", "u", "u"), [(0, 1), (0, 2), (0, 1), (0, 1), (0, 1), (0, 1), (rlo, rhi)]),
]:
    polys = [bnb.Poly(expr, vs, tys, rngs, nm) for nm, expr in exprs]
    n_, _, fail_ = bnb.bnb(polys, tys, rngs, maxboxes=5000, verbose=False)
    print(f"  {jname}: boxes={n_}, fail={len(fail_)} (must be > 0)")
    assert len(fail_) > 0

# Near-tangency point inside the open domain: d = (1+r)*s, large t, eta >> t (kap small)
r_w, s_w = 0.35265, 0.1
d_w = (1 + r_w) * s_w
t_w, eta_w = 1e6, 1e12  # kap = t/eta = 1e-6
X_w, _, _ = arm_X(r_w, d_w, s_w, t_w, eta_w, 1.0, 1.0)
Y_w = -X_w
phi_w = Y_w.real + Y_w.imag ** 2 / (2 * (1 + r_w)) - r_w
print(f"  Explicit near-zero in-domain witness: |X_F|={abs(X_w):.6f} < 1, Im(Y_F)={Y_w.imag:.6f} > 0, Phi_r-r={phi_w:.3e}")
assert abs(X_w) < 1 and Y_w.imag > 0 and 0 < phi_w < 1e-5
print("[OK] All negative controls passed.")
