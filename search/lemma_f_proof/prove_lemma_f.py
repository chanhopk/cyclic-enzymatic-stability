"""Exact computer-assisted proof (T2) of Lemma F for all alpha, beta in [0, 1] and r in [rlo, 1].

Statement (Lemma F):
  For r in [1/3, 1) (covering [1/2.8356, 1) and [1/2.835, 1)), all d, s, t, e > 0,
  and all alpha, beta in [0, 1] satisfying Im(Y_F) > 0 (i.e. Nim < 0) and |X_F| < 1 (mod < 0),
  we have Phi_r(Y_F) >= r (equivalently H >= 0), in fact strictly H > 0.

Proof decomposition:
  1. SC0: |A|^2 - 1 > 0 for all d,s,t>0, alpha,beta in [0,1], r in [rlo, 1].
  2. SC1: t*c1 = Im(A)*Re(tB) - Re(A)*Im(tB) > 0 for all d,s,t>0, alpha,beta in [0,1], r in [rlo, 1].
  3. Outside {d < 1, s < 1}: B2 = d*(1 + s/t) + (1+r)*s > max(d, (1+r)*s) >= 1,
     hence |B|^2 - 1 >= B2^2 - 1 > 0. Together with SC0 and SC1 this implies
     |X_F|^2 - 1 = ((|B|^2-1)*eta^2 + 2*c1*eta + (|A|^2-1))/(1+eta^2) > 0, so {|X_F|<1} is empty.
  4. Inside {0 < d < 1, 0 < s < 1}: cover by four overlapping blow-up / regular charts:
     - RegI:     s = u*t,  d, t, u in (0, 1], eta in (0, inf)        [covers s <= t <= 1]
     - RegII:    t = v*s,  d, s, v in (0, 1], eta in (0, inf)        [covers t <= s <= 1]
     - RegIII_F1: tau = 1/t in (0, 1], kap = 1/(eta*tau) in (0, inf),
                 d = (1+r)*s + dl, dl in [0, 1], s in (0, 1]         [covers t >= 1, d >= (1+r)s]
     - RegIII_F2: tau = 1/t in (0, 1], kap = 1/(eta*tau) in (0, inf),
                 s = (d + dl)/(1+r), dl in [0, 2], d in (0, 1]       [covers t >= 1, d <= (1+r)s]
     In RegI and RegII, we certify the S-procedure disjunction
       (H > 0) OR (eta*H + mu_new*Nim > 0) OR (Nim > 0) OR (mod > 0),
     where mu_new = eta^2*(eta*B2 + 1 + r) + 3*(1 + r) > 0 strictly on the open domain.
     In RegIII_F1 and RegIII_F2, we certify (H > 0) OR (-YI > 0) OR (mod > 0).

Usage:
  prove_lemma_f.py [search|replay] [b|b0] [rlo] [rhi]
  Default: search b 1/3 1
"""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(PROJ / "search" / "finite_R_proof"))
sys.path.insert(0, str(PROJ / "search" / "finite_R_detachment"))

import bnb
from lemmas import reim, d, s, t, e, al, be, rs, I, SC0_job, SC1_job
from polys import F_poly
from fchart import arm_X

eta, u, v, tau, kap, dl = sp.symbols("eta u v tau kap dl", positive=True)


def clear(expr, allowed_denom_syms=()):
    n_, d_ = sp.fraction(sp.together(expr))
    assert d_.free_symbols <= set(allowed_denom_syms) | {rs}, f"Unexpected denominator {d_}"
    return sp.expand(n_)


def build_expressions(b0: bool):
    a = d / rs
    al_ = sp.Integer(1) if b0 else al
    be_ = sp.Integer(1) if b0 else be
    P = 1 - al_ * a * s + I * (a + s)
    Q = 1 - be_ * d * t + I * (d + t)
    A = sp.expand(P * Q)
    B = rs + (1 + rs) * (s / t) - (al_ + be_) * d * s + I * (d * (1 + s / t) + (1 + rs) * s)
    Nn = A + I * eta * B
    Nr, Ni = reim(Nn)
    D = sp.expand(Nr ** 2 + Ni ** 2)
    Y = sp.expand(-Nn * (1 + I * eta))
    YR, YI = reim(Y)
    H = sp.expand(2 * (1 + rs) * (1 + eta ** 2) * (YR - rs * (1 + eta ** 2)) + YI ** 2)
    Nim = sp.expand(Ni + eta * Nr)
    mod = sp.expand(D - (1 + eta ** 2))
    B2 = sp.im(B)
    mu_new = eta ** 2 * (eta * B2 + 1 + rs) + 3 * (1 + rs)
    M_new = sp.expand(eta * H + mu_new * Nim)

    # Regular chart for t >= 1: tau = 1/t, kap = t/eta = 1/(eta*tau)
    Qt = (-be_ * d + I) + tau * (1 + I * d)
    Bk = rs + (1 + rs) * s * tau - (al_ + be_) * d * s + I * (d * (1 + s * tau) + (1 + rs) * s)
    Nnk = sp.expand(kap * P * Qt + I * Bk)
    Nrk, Nik = reim(Nnk)
    Dk = sp.expand(Nrk ** 2 + Nik ** 2)
    denom2 = kap ** 2 * tau ** 2 + 1
    Yk = sp.expand(-Nnk * (kap * tau + I))
    YRk, YIk = reim(Yk)
    Hk = sp.expand(2 * (1 + rs) * denom2 * (YRk - rs * denom2) + YIk ** 2)
    inf_YIk = sp.expand(-YIk)
    modk = sp.expand(Dk - denom2)

    return dict(
        H=H, Nim=Nim, mod=mod, M_new=M_new,
        Hk=Hk, inf_YIk=inf_YIk, modk=modk,
    )


def verify_symbolic_and_numeric(ex, b0: bool):
    # 1. Symbolic check vs polys.F_poly
    H_ref, YI_ref, mod_ref = F_poly(rs)
    if b0:
        H_ref = H_ref.subs({al: 1, be: 1})
        YI_ref = YI_ref.subs({al: 1, be: 1})
        mod_ref = mod_ref.subs({al: 1, be: 1})
    assert sp.simplify(ex["H"].subs(eta, e * t) - H_ref) == 0, "H != F_poly"
    assert sp.simplify(-ex["Nim"].subs(eta, e * t) - YI_ref) == 0, "-Nim != YI_ref"
    assert sp.simplify(ex["mod"].subs(eta, e * t) - mod_ref) == 0, "mod != mod_ref"

    # 2. Symbolic check of Region III chart identity
    H_chk = sp.together(ex["H"].subs({t: 1 / tau, eta: 1 / (kap * tau)}) * kap ** 4 * tau ** 4 - ex["Hk"])
    Nim_chk = sp.together(ex["Nim"].subs({t: 1 / tau, eta: 1 / (kap * tau)}) * kap ** 2 * tau ** 2 - ex["inf_YIk"])
    mod_chk = sp.together(ex["mod"].subs({t: 1 / tau, eta: 1 / (kap * tau)}) * kap ** 2 * tau ** 2 - ex["modk"])
    assert sp.simplify(H_chk) == 0, f"Hk mismatch: {H_chk}"
    assert sp.simplify(Nim_chk) == 0, f"inf_YIk mismatch: {Nim_chk}"
    assert sp.simplify(mod_chk) == 0, f"modk mismatch: {mod_chk}"

    # 3. Numerical cross-check against fchart.arm_X on all 4 charts
    rng = np.random.default_rng(20261205)
    n = 25000
    extra_vars = () if b0 else (al, be)

    H_I = clear(ex["H"].subs(s, u * t))
    H_II = clear(ex["H"].subs(t, v * s), (v,))
    H_III1 = clear(ex["Hk"].subs(d, (1 + rs) * s + dl))
    H_III2 = clear(ex["Hk"].subs(s, (d + dl) / (1 + rs)))

    fI = sp.lambdify((d, t, u, eta) + extra_vars + (rs,), H_I, "numpy")
    fII = sp.lambdify((d, s, v, eta) + extra_vars + (rs,), H_II, "numpy")
    fIII1 = sp.lambdify((dl, s, tau, kap) + extra_vars + (rs,), H_III1, "numpy")
    fIII2 = sp.lambdify((d, dl, tau, kap) + extra_vars + (rs,), H_III2, "numpy")

    def ev(fn, x0, x1, x2, x3, aa, bb, rr):
        return fn(x0, x1, x2, x3, rr) if b0 else fn(x0, x1, x2, x3, aa, bb, rr)

    rr = rng.uniform(1 / 3, 1.0, n)
    aa, bb = (np.ones(n), np.ones(n)) if b0 else rng.random((2, n))
    ee = np.exp(rng.normal(0, 2.0, n))

    dd, tt, uu = rng.uniform(1e-4, 1.0, (3, n))
    X, _, _ = arm_X(rr, dd, uu * tt, tt, ee, aa, bb); Yf = -X
    phi_ref = Yf.real + Yf.imag ** 2 / (2 * (1 + rr)) - rr
    phi_I = ev(fI, dd, tt, uu, ee, aa, bb, rr) / (2 * (1 + rr) * rr ** 2 * (1 + ee ** 2) ** 2)
    errI = float(np.max(np.abs(phi_ref - phi_I) / (np.abs(phi_ref) + 1e-12)))

    dd, ss, vv = rng.uniform(1e-4, 1.0, (3, n))
    X, _, _ = arm_X(rr, dd, ss, vv * ss, ee, aa, bb); Yf = -X
    phi_ref = Yf.real + Yf.imag ** 2 / (2 * (1 + rr)) - rr
    phi_II = ev(fII, dd, ss, vv, ee, aa, bb, rr) / (2 * (1 + rr) * rr ** 2 * vv ** 2 * (1 + ee ** 2) ** 2)
    errII = float(np.max(np.abs(phi_ref - phi_II) / (np.abs(phi_ref) + 1e-12)))

    ss = rng.uniform(1e-4, 0.4, n); dlv = rng.uniform(0.0, 0.4, n); dd = (1 + rr) * ss + dlv
    tauv = rng.uniform(1e-4, 1.0, n); kapv = np.exp(rng.normal(0, 2.0, n))
    X, _, _ = arm_X(rr, dd, ss, 1 / tauv, 1 / (kapv * tauv), aa, bb); Yf = -X
    phi_ref = Yf.real + Yf.imag ** 2 / (2 * (1 + rr)) - rr
    phi_III1 = ev(fIII1, dlv, ss, tauv, kapv, aa, bb, rr) / (2 * (1 + rr) * rr ** 2 * (kapv ** 2 * tauv ** 2 + 1) ** 2)
    errIII1 = float(np.max(np.abs(phi_ref - phi_III1) / (np.abs(phi_ref) + 1e-12)))

    dd = rng.uniform(1e-4, 0.8, n); dlv = rng.uniform(0.0, 0.8, n); ss = (dd + dlv) / (1 + rr)
    X, _, _ = arm_X(rr, dd, ss, 1 / tauv, 1 / (kapv * tauv), aa, bb); Yf = -X
    phi_ref = Yf.real + Yf.imag ** 2 / (2 * (1 + rr)) - rr
    phi_III2 = ev(fIII2, dd, dlv, tauv, kapv, aa, bb, rr) / (2 * (1 + rr) * rr ** 2 * (1 + rr) ** 2 * (kapv ** 2 * tauv ** 2 + 1) ** 2)
    errIII2 = float(np.max(np.abs(phi_ref - phi_III2) / (np.abs(phi_ref) + 1e-12)))

    assert max(errI, errII, errIII1, errIII2) < 1e-10, (errI, errII, errIII1, errIII2)
    print(f"[check] b0={b0}: symbolic match OK; arm_X max rel errs: I={errI:.2e}, II={errII:.2e}, III1={errIII1:.2e}, III2={errIII2:.2e}")
    return dict(errI=errI, errII=errII, errIII1=errIII1, errIII2=errIII2)


def make_jobs(ex, b0: bool, rlo: sp.Rational, rhi: sp.Rational):
    ab_vars = () if b0 else (al, be)
    ab_types = () if b0 else ("u", "u")
    ab_ranges = [] if b0 else [(0, 1), (0, 1)]

    return [
        (
            "SC0",
            [("c0", SC0_job(b0)["c0"])],
            (d, s, t, e) + ab_vars + (rs,),
            ("c", "c", "c", "c") + ab_types + ("u",),
            [(0, 1)] * 4 + ab_ranges + [(rlo, rhi)],
        ),
        (
            "SC1",
            [("c1", SC1_job(b0)["c1"])],
            (d, s, t, e) + ab_vars + (rs,),
            ("c", "c", "c", "c") + ab_types + ("u",),
            [(0, 1)] * 4 + ab_ranges + [(rlo, rhi)],
        ),
        (
            "RegI",
            [
                ("H", clear(ex["H"].subs(s, u * t))),
                ("M_new", clear(ex["M_new"].subs(s, u * t))),
                ("inf_Nim", clear(ex["Nim"].subs(s, u * t))),
                ("inf_mod", clear(ex["mod"].subs(s, u * t))),
            ],
            (d, t, u, eta) + ab_vars + (rs,),
            ("o0", "o0", "o0", "c") + ab_types + ("u",),
            [(0, 1)] * 4 + ab_ranges + [(rlo, rhi)],
        ),
        (
            "RegII",
            [
                ("H", clear(ex["H"].subs(t, v * s), (v,))),
                ("M_new", clear(ex["M_new"].subs(t, v * s), (v,))),
                ("inf_Nim", clear(ex["Nim"].subs(t, v * s), (v,))),
                ("inf_mod", clear(ex["mod"].subs(t, v * s), (v,))),
            ],
            (d, s, v, eta) + ab_vars + (rs,),
            ("o0", "o0", "o0", "c") + ab_types + ("u",),
            [(0, 1)] * 4 + ab_ranges + [(rlo, rhi)],
        ),
        (
            "RegIII_F1",
            [
                ("H", clear(ex["Hk"].subs(d, (1 + rs) * s + dl))),
                ("inf_YI", clear(ex["inf_YIk"].subs(d, (1 + rs) * s + dl))),
                ("inf_mod", clear(ex["modk"].subs(d, (1 + rs) * s + dl))),
            ],
            (dl, s, tau, kap) + ab_vars + (rs,),
            ("u", "o0", "o0", "c") + ab_types + ("u",),
            [(0, 1), (0, 1), (0, 1), (0, 1)] + ab_ranges + [(rlo, rhi)],
        ),
        (
            "RegIII_F2",
            [
                ("H", clear(ex["Hk"].subs(s, (d + dl) / (1 + rs)))),
                ("inf_YI", clear(ex["inf_YIk"].subs(s, (d + dl) / (1 + rs)))),
                ("inf_mod", clear(ex["modk"].subs(s, (d + dl) / (1 + rs)))),
            ],
            (d, dl, tau, kap) + ab_vars + (rs,),
            ("o0", "u", "o0", "c") + ab_types + ("u",),
            [(0, 1), (0, 2), (0, 1), (0, 1)] + ab_ranges + [(rlo, rhi)],
        ),
    ]


def main():
    mode_op = sys.argv[1] if len(sys.argv) > 1 else "search"
    b_mode = sys.argv[2] if len(sys.argv) > 2 else "b"
    rlo = sp.Rational(sys.argv[3] if len(sys.argv) > 3 else "1/3")
    rhi = sp.Rational(sys.argv[4] if len(sys.argv) > 4 else "1")
    assert mode_op in ("search", "replay")
    assert b_mode in ("b", "b0")
    b0 = (b_mode == "b0")

    data_dir = HERE / "data"
    data_dir.mkdir(exist_ok=True)

    ex = build_expressions(b0)
    errs = verify_symbolic_and_numeric(ex, b0)
    jobs = make_jobs(ex, b0, rlo, rhi)

    r_tag = f"{str(rlo).replace('/', 'o')}_{str(rhi).replace('/', 'o')}"
    summary_rows = []
    t_all = time.time()
    for jname, exprs, vs, tys, rngs in jobs:
        t0 = time.time()
        polys = [bnb.Poly(expr, vs, tys, rngs, nm) for nm, expr in exprs]
        out_path = data_dir / f"F_{jname}_{b_mode}_r_{r_tag}.json"
        if mode_op == "replay":
            J = json.loads(out_path.read_text())
            assert J["job"] == jname and J["mode"] == b_mode and J["rlo"] == str(rlo) and J["rhi"] == str(rhi), "Metadata mismatch"
            assert J["polys"] == [p.name for p in polys] and J["degs"] == [list(p.degs) for p in polys], "Poly mismatch"
            tree = [(tok[0], int(tok[1:])) for tok in J["tree"].split(",") if tok]
            t1 = time.time()
            leaves, zl, nodes = bnb.replay_exact(polys, tys, tree)
            elapsed = time.time() - t0
            print(f"  [REPLAY OK] {jname:10s} mode={b_mode} nodes={nodes:3d} leaves={leaves:3d} zero_leaves={zl:2d} exact_time={time.time()-t1:.2f}s")
        else:
            tree = []
            n, c, fail = bnb.bnb(polys, tys, rngs, maxboxes=100000, verbose=False, tree=tree)
            assert not fail, f"{jname} failed: {fail[:5]}"
            t1 = time.time()
            leaves, zl, nodes = bnb.replay_exact(polys, tys, tree)
            elapsed = time.time() - t0
            rec = {
                "lemma": "F",
                "job": jname,
                "mode": b_mode,
                "rlo": str(rlo),
                "rhi": str(rhi),
                "vars": [str(v) for v in vs],
                "types": list(tys),
                "ranges": [[str(a_), str(b_)] for a_, b_ in rngs],
                "polys": [p.name for p in polys],
                "degs": [list(p.degs) for p in polys],
                "nodes": nodes,
                "leaves": leaves,
                "zero_leaves": zl,
                "exact_replay": "OK",
                "arm_X_checks": errs,
                "tree": "".join(("L%d," % val if k == "L" else "S%d," % val) for k, val in tree),
            }
            out_path.write_text(json.dumps(rec, indent=2) + "\n")
            print(f"  [CERT+REPLAY OK] {jname:10s} mode={b_mode} boxes={n:3d} leaves={leaves:3d} zero_leaves={zl:2d} exact_time={time.time()-t1:.2f}s -> {out_path.name}")
        summary_rows.append(dict(job=jname, nodes=nodes, leaves=leaves, zero_leaves=zl, time_s=round(elapsed, 3)))

    print(f"DONE ({mode_op}, mode={b_mode}, r=[{rlo}, {rhi}]): total {sum(r['leaves'] for r in summary_rows)} exact leaves in {time.time()-t_all:.2f}s")


if __name__ == "__main__":
    main()
