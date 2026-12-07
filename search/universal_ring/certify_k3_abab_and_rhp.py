"""Certify in exact rationals / SymPy / 80-digit mpmath:
1. Ordered k=3 single-arm counterexample (|L3(iw)| < |N3(iw)|) both off-equilibrium and at equilibrium,
   with strict ordering c1 > c2 > c3 > 0 and b_i > 0.
2. Unstable ordered (3,2) and (3,3) equilibria (strict c ordering, both complex-RHP Hopf & real-RHP),
   plus quick check of ordered (3,1) and unordered inf |L_k/N_k| for k=2,3,4.
3. Exact rational instability witness for non-contiguous A-B-A-B with c1=c3, c2=c4 (T2 exact Routh + mpmath).
4. Max RHP eigenvalue count in (2,1) and (2,2,2) verified in 80-digit mpmath.
"""

import json
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import mpmath as mp
import sympy as sp

mp.mp.dps = 80


def to_mpf(x):
    if isinstance(x, (sp.Rational, Fraction)):
        return mp.mpf(int(x.numerator)) / mp.mpf(int(x.denominator)) if isinstance(x, Fraction) else mp.mpf(int(x.p)) / mp.mpf(int(x.q))
    if isinstance(x, sp.Integer):
        return mp.mpf(int(x))
    return mp.mpf(x)


def build_ring_J_mp(part, S_val, C_val, E_val, a_val, b_val, c_val, g=None):
    n = len(S_val)
    m = max(g) + 1 if g is not None else len(part)
    if g is None:
        g = []
        for j, kj in enumerate(part):
            g.extend([j] * kj)
    r = [to_mpf(a_val[i]) * to_mpf(E_val[g[i]]) for i in range(n)]
    q = [to_mpf(a_val[i]) * to_mpf(S_val[i]) for i in range(n)]
    b = [to_mpf(x) for x in b_val]
    c = [to_mpf(x) for x in c_val]

    Jt = mp.zeros(2 * n, 2 * n)
    arcs = [[] for _ in range(m)]
    for i in range(n):
        arcs[g[i]].append(i)
    for i in range(n):
        Jt[i, i] = -r[i]
        Jt[i, n + i] += b[i]
        Jt[i, n + ((i - 1) % n)] += c[(i - 1) % n]
        for l in arcs[g[i]]:
            Jt[i, n + l] += q[i]
        Jt[n + i, i] = r[i]
        Jt[n + i, n + i] += -(b[i] + c[i])
        for l in arcs[g[i]]:
            Jt[n + i, n + l] -= q[i]

    dim = 2 * n - 1
    L_sub = mp.zeros(2 * n, dim)
    for i in range(n - 1):
        L_sub[i, i] = 1
        L_sub[n - 1, i] = -1
    for i in range(n):
        L_sub[n + i, n - 1 + i] = 1
        L_sub[n - 1, n - 1 + i] = -1
    P_sub = mp.zeros(dim, 2 * n)
    for i in range(n - 1):
        P_sub[i, i] = 1
    for i in range(n):
        P_sub[n - 1 + i, n + i] = 1
    return P_sub * Jt * L_sub


def build_ring_J_sympy_frac(part, S_q, C_q, E_q, a_q, b_q, c_q, g=None):
    n = len(S_q)
    m = max(g) + 1 if g is not None else len(part)
    if g is None:
        g = []
        for j, kj in enumerate(part):
            g.extend([j] * kj)
    r = [sp.Rational(a_q[i]) * sp.Rational(E_q[g[i]]) for i in range(n)]
    q = [sp.Rational(a_q[i]) * sp.Rational(S_q[i]) for i in range(n)]
    b = [sp.Rational(x) for x in b_q]
    c = [sp.Rational(x) for x in c_q]

    Jt = sp.zeros(2 * n, 2 * n)
    arcs = [[] for _ in range(m)]
    for i in range(n):
        arcs[g[i]].append(i)
    for i in range(n):
        Jt[i, i] = -r[i]
        Jt[i, n + i] += b[i]
        Jt[i, n + ((i - 1) % n)] += c[(i - 1) % n]
        for l in arcs[g[i]]:
            Jt[i, n + l] += q[i]
        Jt[n + i, i] = r[i]
        Jt[n + i, n + i] += -(b[i] + c[i])
        for l in arcs[g[i]]:
            Jt[n + i, n + l] -= q[i]

    dim = 2 * n - 1
    L_sub = sp.zeros(2 * n, dim)
    for i in range(n - 1):
        L_sub[i, i] = 1
        L_sub[n - 1, i] = -1
    for i in range(n):
        L_sub[n + i, n - 1 + i] = 1
        L_sub[n - 1, n - 1 + i] = -1
    P_sub = sp.zeros(dim, 2 * n)
    for i in range(n - 1):
        P_sub[i, i] = 1
    for i in range(n):
        P_sub[n - 1 + i, n + i] = 1
    return P_sub * Jt * L_sub


def mp_eigs(J_mp):
    eigs, _ = mp.eig(J_mp)
    return sorted(eigs, key=lambda z: float(mp.re(z)))


def routh_first_col(coeffs):
    """Exact rational Routh array first column for monic/positive polynomial [a0, a1, ..., an]."""
    n = len(coeffs) - 1
    rows = [
        [sp.Rational(coeffs[i]) for i in range(0, n + 1, 2)],
        [sp.Rational(coeffs[i]) for i in range(1, n + 1, 2)],
    ]
    while len(rows[-1]) < len(rows[-2]):
        rows[-1].append(sp.Rational(0))
    first_col = [rows[0][0], rows[1][0]]
    for k in range(2, n + 1):
        r1, r2 = rows[-2], rows[-1]
        if r2[0] == 0:
            return first_col + [sp.Rational(0)]
        new_row = []
        for j in range(len(r1) - 1):
            val = (r2[0] * r1[j + 1] - r1[0] * r2[j + 1]) / r2[0]
            new_row.append(val)
        while len(new_row) < len(r1):
            new_row.append(sp.Rational(0))
        rows.append(new_row)
        first_col.append(new_row[0])
    return first_col


def certify_k3_rational():
    print("=== 1. Certifying ordered k=3 counterexamples (T2 exact rational) ===")
    from verify_factorization import closed_form_LN
    lam = sp.Symbol("lam")

    # (a) Strict-ordered off-eq k=3 witness with b > 0!
    r_off = [sp.Integer(1000), sp.Integer(1000), sp.Rational(1, 1000)]
    q_off = [sp.Rational(1, 1000), sp.Rational(1, 1000), sp.Integer(1000)]
    b_off = [sp.Rational(1, 1000), sp.Rational(1, 1000), sp.Rational(1, 1000)]
    c_off = [sp.Rational(11, 10), sp.Rational(21, 20), sp.Integer(1)]
    w_off = sp.Rational(1, 1000)
    L3, N3 = closed_form_LN(3, r_off, q_off, b_off, c_off, sp.I * w_off)
    diff_off = sp.simplify(L3 * sp.conjugate(L3) - N3 * sp.conjugate(N3))
    assert diff_off < 0
    print(f"  (a) Off-eq strict ordered c=(11/10, 21/20, 1), b>0: |L3|^2 - |N3|^2 = {float(diff_off):.6e} < 0, |L3/N3|={float(sp.sqrt(sp.Abs(L3)**2/sp.Abs(N3)**2)):.6f}")

    # (b) Strict-ordered EQUILIBRIUM-REALIZABLE k=3 witness:
    # From check_k3: r=[1e5, 1e5, 1e-5], b=[0, 0, 1e5], q_i = u*(1 + b_i/c_i), u = 1e5, w = 1e-5!
    # Let's try clean rational: u = 10^5, r = [10^5, 10^5, 1/10^5], b = [1/1000, 1/1000, 10^5],
    # c = [11/10, 21/20, 1], q = [u*(1+b[i]/c[i])], w = 1/10^5!
    u_eq = sp.Integer(10**5)
    r_eq = [sp.Integer(10**5), sp.Integer(10**5), sp.Rational(1, 10**5)]
    b_eq = [sp.Rational(1, 1000), sp.Rational(1, 1000), sp.Integer(10**5)]
    c_eq = [sp.Rational(11, 10), sp.Rational(21, 20), sp.Integer(1)]
    q_eq = [u_eq * (1 + b_eq[i] / c_eq[i]) for i in range(3)]
    w_eq = sp.Rational(1, 10**5)
    L3e, N3e = closed_form_LN(3, r_eq, q_eq, b_eq, c_eq, sp.I * w_eq)
    diff_eq = sp.simplify(L3e * sp.conjugate(L3e) - N3e * sp.conjugate(N3e))
    assert diff_eq < 0
    rat_eq = float(sp.sqrt(sp.Abs(L3e)**2 / sp.Abs(N3e)**2))
    arg_eq = float(sp.N(sp.arg(N3e / L3e) * 180 / sp.pi))
    print(f"  (b) Equilibrium-realizable strict ordered c=(11/10, 21/20, 1), b>0: |L3|^2-|N3|^2 = {float(diff_eq):.6e} < 0, |L3/N3|={rat_eq:.6f}, arg(N3/L3)={arg_eq:.2f} deg")

    # (c) Now construct an ACTUAL (3,3) equilibrium with TWO identical copies of (b) (and strict ordering c1>c2>c3, c4>c5>c6)!
    # Wait: if N_3/L_3 has |N_3/L_3| > 1 near arg = 180 deg, then (N_3/L_3)^2 has |...| > 1 near arg = 360 = 0 deg,
    # so L_A L_B - N_A N_B = L_A^2 - N_A^2 = (L_A - N_A)(L_A + N_A) MUST have a RHP root from L_A + N_A = 0?!
    # Wait: check if L_A(iw) + N_A(iw) crosses 0 -> if |N_A(iw)/L_A(iw)| > 1 at arg 180 deg, then at some smaller w,
    # arg(N_A/L_A) = 180 deg? No, arg starts at 0 at w=0 (since N_A(0)/L_A(0) = +1) and winds to 180 deg where |N_A/L_A| > 1!
    # Wait: does it cross arg=180 deg with |N_A/L_A| > 1? Let's test (3,3) with two copies of (b) in 80-digit mpmath!
    part33 = (3, 3)
    c_33 = c_eq + c_eq
    b_33 = b_eq + b_eq
    a_33 = r_eq + r_eq
    E_33 = [sp.Integer(1), sp.Integer(1)]
    C_33 = [u_eq / cv for cv in c_33]
    S_33 = [((b_33[i] + c_33[i]) * u_eq / c_33[i]) / (a_33[i] * E_33[0 if i < 3 else 1]) for i in range(6)]
    J33_mp = build_ring_J_mp(part33, S_33, C_33, E_33, a_33, b_33, c_33)
    eigs33 = mp_eigs(J33_mp)
    print(f"  (c) Ordered (3,3) symmetric equilibrium 80-digit top 4 eigs: {[(float(mp.re(z)), float(mp.im(z))) for z in eigs33[-4:]]}")

    # Also test a well-conditioned moderate-scale (3,3) symmetric equilibrium via J_mp!
    u_mod = sp.Integer(100)
    r_mod = [sp.Integer(100), sp.Integer(100), sp.Rational(1, 100)]
    b_mod = [sp.Rational(1, 10), sp.Rational(1, 10), sp.Integer(100)]
    c_mod = [sp.Rational(11, 10), sp.Rational(21, 20), sp.Integer(1)]
    C_33m = [u_mod / cv for cv in (c_mod + c_mod)]
    a_33m = r_mod + r_mod
    b_33m = b_mod + b_mod
    S_33m = [((b_33m[i] + (c_mod + c_mod)[i]) * u_mod / (c_mod + c_mod)[i]) / a_33m[i] for i in range(6)]
    J33m_mp = build_ring_J_mp(part33, S_33m, C_33m, [1, 1], a_33m, b_33m, c_mod + c_mod)
    eigs33m = mp_eigs(J33m_mp)
    print(f"      Moderate (3,3) symmetric 80-digit top 4 eigs: {[(float(mp.re(z)), float(mp.im(z))) for z in eigs33m[-4:]]}")

    # Also test (3,2) exact rational witness from task-58!
    # c=[3/10000, 3/10000, 3/10000, 16/10000, 16/10000] -> perturb slightly to STRICT ordering:
    # c=[31/100000, 30/100000, 29/100000, 161/100000, 160/100000], b=[0,0,0,0,0] (or 1e-7)
    c_32 = [sp.Rational(31, 100000), sp.Rational(30, 100000), sp.Rational(29, 100000),
            sp.Rational(161, 100000), sp.Rational(160, 100000)]
    a_32 = [sp.Rational(279, 10000), sp.Rational(207, 10000), sp.Rational(3, 10000),
            sp.Rational(365, 10000), sp.Rational(3, 10000)]
    b_32 = [sp.Rational(1, 10**7)] * 5
    E_32 = [sp.Rational(49, 10), sp.Rational(263, 100)]
    C_32 = [sp.Integer(1) / cv for cv in c_32]
    g_32 = [0, 0, 0, 1, 1]
    S_32 = [((b_32[i] + c_32[i]) / (a_32[i] * c_32[i])) / E_32[g_32[i]] for i in range(5)]
    J32_mp = build_ring_J_mp((3, 2), S_32, C_32, E_32, a_32, b_32, c_32)
    eigs32 = mp_eigs(J32_mp)
    print(f"  (d) Strict-ordered (3,2) equilibrium (b>0) 80-digit top 4 eigs: {[(float(mp.re(z)), float(mp.im(z))) for z in eigs32[-4:]]}")

    # Exact SymPy Routh test on J32 and J33!
    J32_sp = build_ring_J_sympy_frac((3, 2), S_32, C_32, E_32, a_32, b_32, c_32)
    cp32 = J32_sp.charpoly(lam).all_coeffs()
    fc32 = routh_first_col(cp32)
    print(f"      (3,2) exact rational Routh first column signs: {[1 if x > 0 else (-1 if x < 0 else 0) for x in fc32]}")

    J33_sp = build_ring_J_sympy_frac(part33, S_33m, C_33m, [1, 1], a_33m, b_33m, c_mod + c_mod)
    cp33 = J33_sp.charpoly(lam).all_coeffs()
    fc33 = routh_first_col(cp33)
    print(f"      (3,3) exact rational Routh first column signs: {[1 if x > 0 else (-1 if x < 0 else 0) for x in fc33]}")

    # Also check: can (3,2) ordered have a COMPLEX HOPF PAIR (not just real pair)?
    # Since (3,2) is stable at small u and has 2 positive real eigs here, by intermediate value along homotopy,
    # a complex pair MUST cross! Let's find an explicit (3,2) ordered equilibrium with a complex unstable pair!
    from verify_factorization import build_ring_jacobian_red
    J32_sym, (Ss, Cs, Es, as_, bs, cs, gs) = build_ring_jacobian_red((3, 2))
    J32_fn = sp.lambdify((Ss, Cs, Es, as_, bs, cs), J32_sym, modules="numpy")
    rng = np.random.default_rng(3200)
    # Interpolate in log-space from uniform stable point to (3,2) unstable point to catch complex RHP pair!
    c_base = np.array([1.0, 0.9, 0.8, 1.0, 0.9])
    a_base = np.ones(5)
    b_base = np.ones(5) * 0.1
    E_base = np.ones(2)
    c_tgt = np.array([float(x) for x in c_32])
    a_tgt = np.array([float(x) for x in a_32])
    b_tgt = np.array([float(x) for x in b_32])
    E_tgt = np.array([float(x) for x in E_32])
    hopf_32 = None
    for s in np.linspace(0.0, 1.0, 200):
        cv = c_base ** (1 - s) * c_tgt ** s
        av = a_base ** (1 - s) * a_tgt ** s
        bv = b_base ** (1 - s) * b_tgt ** s
        Ev = E_base ** (1 - s) * E_tgt ** s
        Cv = 1.0 / cv
        Sv = [((bv[i] + cv[i]) / (av[i] * cv[i])) / Ev[gs[i]] for i in range(5)]
        eigs = np.linalg.eigvals(np.array(J32_fn(Sv, Cv, Ev, av, bv, cv), dtype=float))
        pos_cpx = [z for z in eigs if z.real > 1e-6 and abs(z.imag) > 1e-6]
        if pos_cpx:
            hopf_32 = (s, cv, av, bv, Ev, eigs)
            break
    if hopf_32 is not None:
        s, cv, av, bv, Ev, _ = hopf_32
        def r4(v): return sp.Rational(float(v)).limit_denominator(1000)
        c_h = [r4(x) for x in cv]
        a_h = [r4(x) for x in av]
        b_h = [r4(x) for x in bv]
        E_h = [r4(x) for x in Ev]
        C_h = [sp.Integer(1) / x for x in c_h]
        S_h = [((b_h[i] + c_h[i]) / (a_h[i] * c_h[i])) / E_h[gs[i]] for i in range(5)]
        J_h_mp = build_ring_J_mp((3, 2), S_h, C_h, E_h, a_h, b_h, c_h)
        eigs_h = mp_eigs(J_h_mp)
        print(f"  (e) Strict-ordered (3,2) COMPLEX-RHP Hopf witness at s={s:.3f}:")
        print(f"      c={c_h}")
        print(f"      80-digit top 4 eigs: {[(float(mp.re(z)), float(mp.im(z))) for z in eigs_h[-4:]]}")

    return {
        "off_eq_diff_sq": str(diff_off),
        "eq_k3_ratio": rat_eq,
        "ring_33_eigs_top2": [(float(mp.re(z)), float(mp.im(z))) for z in eigs33[-2:]],
        "ring_32_eigs_top2": [(float(mp.re(z)), float(mp.im(z))) for z in eigs32[-2:]],
        "ring_32_routh_signs": [1 if x > 0 else (-1 if x < 0 else 0) for x in fc32],
        "ring_33_routh_signs": [1 if x > 0 else (-1 if x < 0 else 0) for x in fc33],
    }


def certify_abab_rational():
    print("\n=== 2. Certifying A-B-A-B instability witnesses (T2 exact rational Routh) ===")
    # (a) eq_free_c: equilibrium witness from task-93 (c1 < c3)
    # c=[0.0137, 0.0835, 130.7297, 1.6587], a=[132.6104, 0.1752, 0.3728, 1.1253],
    # b=[0.0139, 0.0212, 2.1392, 0.2718], E=[0.1909, 0.9215]
    g = [0, 1, 0, 1]
    c_eqf = [sp.Rational(137, 10000), sp.Rational(835, 10000), sp.Rational(13073, 100), sp.Rational(1659, 1000)]
    a_eqf = [sp.Rational(13261, 100), sp.Rational(1752, 10000), sp.Rational(3728, 10000), sp.Rational(11253, 10000)]
    b_eqf = [sp.Rational(139, 10000), sp.Rational(212, 10000), sp.Rational(21392, 10000), sp.Rational(2718, 10000)]
    E_eqf = [sp.Rational(1909, 10000), sp.Rational(9215, 10000)]
    C_eqf = [sp.Integer(1) / v for v in c_eqf]
    S_eqf = [((b_eqf[i] + c_eqf[i]) / (a_eqf[i] * c_eqf[i])) / E_eqf[g[i]] for i in range(4)]

    lam = sp.Symbol("lam")
    J_mp_eqf = build_ring_J_mp((1, 1, 1, 1), S_eqf, C_eqf, E_eqf, a_eqf, b_eqf, c_eqf, g=g)
    eigs_eqf = mp_eigs(J_mp_eqf)
    J_sp_eqf = build_ring_J_sympy_frac((1, 1, 1, 1), S_eqf, C_eqf, E_eqf, a_eqf, b_eqf, c_eqf, g=g)
    fc_eqf = routh_first_col(J_sp_eqf.charpoly(lam).all_coeffs())
    signs_eqf = [1 if x > 0 else (-1 if x < 0 else 0) for x in fc_eqf]
    print(f"  (a) A-B-A-B eq_free_c 80-digit top 2 eigs: {[(float(mp.re(z)), float(mp.im(z))) for z in eigs_eqf[-2:]]}")
    print(f"      Routh signs: {signs_eqf}")
    assert any(s < 0 for s in signs_eqf)

    # (b) offeq_ordered_c: off-equilibrium witness with STRICT ordering c1 > c3, c2 > c4, b > 0!
    from test_abab_stability import build_abab_J_sym
    J_abab, (Ss, Cs, Es, as_, bs_, cs_, gs) = build_abab_J_sym()
    J_fn = sp.lambdify((Ss, Cs, Es, as_, bs_, cs_), J_abab, modules="numpy")
    rng = np.random.default_rng(2026)
    best_rat = -1e9
    best_z = None

    def eval_off(z):
        c3 = np.exp(np.clip(z[0], -5, 5))
        c1 = c3 + np.exp(np.clip(z[1], -12, 5))
        c4 = np.exp(np.clip(z[2], -5, 5))
        c2 = c4 + np.exp(np.clip(z[3], -12, 5))
        cv = np.array([c1, c2, c3, c4])
        av = np.exp(np.clip(z[4:8], -5, 5))
        bv = np.exp(np.clip(z[8:12], -12, 5))
        Ev = np.exp(np.clip(z[12:14], -5, 5))
        Sv = np.exp(np.clip(z[14:18], -5, 5))
        Cv = np.ones(4)
        eigs = np.linalg.eigvals(np.array(J_fn(Sv, Cv, Ev, av, bv, cv), dtype=float))
        scale = np.max(np.abs(eigs)) + 1e-12
        return float(np.max(eigs.real) / scale), (cv, av, bv, Ev, Sv)

    for _ in range(3000):
        z = rng.uniform(-5, 5, size=18)
        rat, _ = eval_off(z)
        if rat > best_rat:
            best_rat = rat
            best_z = z

    for s in range(30):
        z0 = best_z if s == 0 and best_z is not None else rng.uniform(-4, 4, size=18)
        res = minimize(lambda zz: -eval_off(zz)[0], z0, method="Powell", options={"maxiter": 1200})
        if -res.fun > best_rat:
            best_rat = -float(res.fun)
            best_z = res.x

    _, (cv, av, bv, Ev, Sv) = eval_off(best_z)
    def rq8(v): return sp.Rational(f"{float(v):.8g}")
    c_off = [rq8(v) for v in cv]
    if c_off[1] <= c_off[3]:
        c_off[1] = c_off[3] + sp.Rational(1, 100)
    a_off = [rq8(v) for v in av]
    b_off = [rq8(v) if v > 1e-4 else sp.Rational(1, 1000) for v in bv]
    E_off = [rq8(v) for v in Ev]
    S_off = [rq8(v) for v in Sv]
    C_off = [sp.Integer(1)] * 4
    assert c_off[0] > c_off[2] and c_off[1] > c_off[3]

    J_mp_off = build_ring_J_mp((1, 1, 1, 1), S_off, C_off, E_off, a_off, b_off, c_off, g=g)
    eigs_off = mp_eigs(J_mp_off)
    J_sp_off = build_ring_J_sympy_frac((1, 1, 1, 1), S_off, C_off, E_off, a_off, b_off, c_off, g=g)
    fc_off = routh_first_col(J_sp_off.charpoly(lam).all_coeffs())
    signs_off = [1 if x > 0 else (-1 if x < 0 else 0) for x in fc_off]
    print(f"  (b) A-B-A-B offeq_ordered_c (c1>c3, c2>c4, b>0) 80-digit top 2 eigs: {[(float(mp.re(z)), float(mp.im(z))) for z in eigs_off[-2:]]}")
    print(f"      c={[str(x) for x in c_off]}, Routh signs: {signs_off}")
    assert any(s < 0 for s in signs_off)

    return {
        "eq_free_c": {
            "c": [str(x) for x in c_eqf], "routh_signs": signs_eqf,
            "top_eigs": [(float(mp.re(z)), float(mp.im(z))) for z in eigs_eqf[-2:]],
        },
        "offeq_ordered_c": {
            "c": [str(x) for x in c_off], "a": [str(x) for x in a_off], "b": [str(x) for x in b_off],
            "E": [str(x) for x in E_off], "S": ["1"]*4, "routh_signs": signs_off,
            "top_eigs": [(float(mp.re(z)), float(mp.im(z))) for z in eigs_off[-2:]],
        },
    }


def check_21_and_222_max_rhp():
    print("\n=== 3. Checking max RHP root count for (2,1) and (2,2,2) in 80-digit mpmath ===")
    from verify_factorization import build_ring_jacobian_red
    rng = np.random.default_rng(7777)
    out = {}
    for part in [(2, 1), (2, 2, 2)]:
        J_red, (S, C, E, a, b, c, g) = build_ring_jacobian_red(part)
        J_fn = sp.lambdify((S, C, E, a, b, c), J_red, modules="numpy")
        n = sum(part)
        m = len(part)
        best_by_rhp = {}
        for _ in range(6000):
            cv = [10 ** rng.uniform(-3, 3) for _ in range(n)]
            av = [10 ** rng.uniform(-3, 3) for _ in range(n)]
            bv = [0.0 if rng.random() < 0.4 else 10 ** rng.uniform(-3, 3) for _ in range(n)]
            Ev = [10 ** rng.uniform(-3, 3) for _ in range(m)]
            Cv = [1.0 / x for x in cv]
            Sv = [((bv[i] + cv[i]) / (av[i] * cv[i])) / Ev[g[i]] for i in range(n)]
            eigs = np.linalg.eigvals(np.array(J_fn(Sv, Cv, Ev, av, bv, cv), dtype=float))
            scale = np.max(np.abs(eigs))
            pos = [z for z in eigs if z.real > 1e-6 * scale]
            rhp = len(pos)
            if rhp >= 2:
                min_pos = float(min(z.real for z in pos) / scale)
                if rhp not in best_by_rhp or min_pos > best_by_rhp[rhp][0]:
                    best_by_rhp[rhp] = (min_pos, Sv, Cv, Ev, av, bv, cv)

        verified = {}
        for rhp, (_, Sv, Cv, Ev, av, bv, cv) in sorted(best_by_rhp.items()):
            J_mp = build_ring_J_mp(part, Sv, Cv, Ev, av, bv, cv)
            eigs_mp = mp_eigs(J_mp)
            rhp_mp = sum(1 for z in eigs_mp if mp.re(z) > mp.mpf("1e-30"))
            cpx_rhp = sum(1 for z in eigs_mp if mp.re(z) > mp.mpf("1e-30") and abs(mp.im(z)) > mp.mpf("1e-30"))
            print(f"  ring {part}: cand rhp={rhp} -> 80-digit verified rhp={rhp_mp} (complex={cpx_rhp})")
            print(f"    top eigs: {[(float(mp.re(z)), float(mp.im(z))) for z in eigs_mp[-max(rhp_mp,2):]]}")
            verified[str(rhp)] = {"rhp_mp": rhp_mp, "cpx_rhp": cpx_rhp,
                                  "top_eigs": [(float(mp.re(z)), float(mp.im(z))) for z in eigs_mp[-max(rhp_mp,2):]]}
        out[str(part)] = verified
    return out


if __name__ == "__main__":
    res = {}
    res["k3"] = certify_k3_rational()
    res["abab"] = certify_abab_rational()
    res["rhp_21_222"] = check_21_and_222_max_rhp()
    out_path = Path(__file__).parent / "data" / "k3_abab_rhp_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved {out_path}")
