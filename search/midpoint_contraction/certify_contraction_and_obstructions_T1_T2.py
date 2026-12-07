"""Rigorous T1/T2 Certifications & Stiff Nonlinear ODE Periodic-Orbit Hunt:
1. T2 Exact Rational (flint.fmpq_mat Sylvester minors) Full 7D GAS Certificates:
   (a) Wave 6B G_w-obstruction rates at Case B substrate total S_tot = 36 < min(K_tot, F_tot) (8 vertices).
   (b) Ordered 2+2 Case B witness with b_i = 0 and b_i > 0.
   (c) Substrate-rich Case A (S_tot > K_tot + F_tot) on forward-invariant absorbing polytope K_abs (36 vertices!).
2. T1 Arb (flint.arb_mat, 50 digits) Switched-System Instability Certificates (rho(expm(tau2*J2)*expm(tau1*J1)) > 1):
   - Strictly interior states m1, m2 in P^o (all 10 species > 0).
   - Certify real eigenvalue mu < -1 via sign change of charpoly(M) on [-R, -1].
   - Covers 7D (2,2) with b>0, b=0, near-parity (if found), and 11D (2,2,2).
3. Stiff Radau nonlinear ODE multistart check at ALL switching-instability hits (including HIT #29!).
"""
import json
import time
from fractions import Fraction
from pathlib import Path
import numpy as np
from flint import fmpq, fmpq_mat, arb, arb_mat, acb_mat, ctx
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_lyapunov, cholesky

from survey_7d_and_11d_common_P import build_J_red_ring, enumerate_vertices_ring, solve_common_P_3stage

PROJECT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).resolve().parent / "data"


def fmpq_from_frac(fr: Fraction) -> fmpq:
    return fmpq(fr.numerator, fr.denominator)


def build_J_red_fmpq(arc_lengths, S_q, E_q, a_q, b_q, c_q):
    """Exact rational (2n-1)x(2n-1) Jacobian using Fraction entries."""
    m = len(arc_lengths)
    n = sum(arc_lengths)
    dim = 2 * n - 1
    enz_of = []
    for j, kj in enumerate(arc_lengths):
        enz_of.extend([j] * kj)
    Ntot = 2 * n + m
    Jfull = [[Fraction(0)] * Ntot for _ in range(Ntot)]
    for i in range(n):
        j = enz_of[i]
        e_col = n + j
        c_col = n + m + i
        ri = a_q[i] * E_q[j]
        qi = a_q[i] * S_q[i]
        Jfull[i][i] -= ri
        Jfull[i][e_col] -= qi
        Jfull[i][c_col] += b_q[i]
        Jfull[e_col][i] -= ri
        Jfull[e_col][e_col] -= qi
        Jfull[e_col][c_col] += b_q[i] + c_q[i]
        Jfull[c_col][i] += ri
        Jfull[c_col][e_col] += qi
        Jfull[c_col][c_col] -= b_q[i] + c_q[i]
        Jfull[(i + 1) % n][c_col] += c_q[i]

    L = [[Fraction(0)] * dim for _ in range(Ntot)]
    for i in range(n - 1):
        L[i][i] = Fraction(1)
        L[n - 1][i] = Fraction(-1)
    for i in range(n):
        L[n - 1][(n - 1) + i] = Fraction(-1)
        L[n + m + i][(n - 1) + i] = Fraction(1)
        L[n + enz_of[i]][(n - 1) + i] = Fraction(-1)

    P = [[Fraction(0)] * Ntot for _ in range(dim)]
    for i in range(n - 1):
        P[i][i] = Fraction(1)
    for i in range(n):
        P[(n - 1) + i][n + m + i] = Fraction(1)

    # Multiply P * Jfull * L in exact Fraction
    JL = [[sum(Jfull[r][k] * L[k][c] for k in range(Ntot)) for c in range(dim)] for r in range(Ntot)]
    Jred = [[sum(P[r][k] * JL[k][c] for k in range(Ntot)) for c in range(dim)] for r in range(dim)]
    return Jred


def sylvester_spd_exact(M_q):
    """Exact T2 Sylvester check: returns (True, leading_minors_str) iff all leading principal minors of M_q > 0."""
    d = len(M_q)
    # Symmetrize check
    for i in range(d):
        for j in range(i + 1, d):
            assert M_q[i][j] == M_q[j][i], "Matrix must be symmetric"
    minors = []
    for k in range(1, d + 1):
        sub = fmpq_mat([[fmpq_from_frac(M_q[i][j]) for j in range(k)] for i in range(k)])
        det_k = sub.det()
        if det_k <= 0:
            return False, minors
        minors.append(str(det_k))
    return True, minors


def certify_exact_T2_gas(name, arc_lengths, a_q, b_q, c_q, Stot_q, Etot_q, Emin_q=None):
    """Find float P via 3-stage whitened SDP, rationalize P, and certify ALL vertices at T2 exact rational."""
    a_f = np.array([float(x) for x in a_q])
    b_f = np.array([float(x) for x in b_q])
    c_f = np.array([float(x) for x in c_q])
    Stot_f = float(Stot_q)
    Etot_f = np.array([float(x) for x in Etot_q])
    Emin_f = np.zeros_like(Etot_f) if Emin_q is None else np.array([float(x) for x in Emin_q])

    vs_f = enumerate_vertices_ring(arc_lengths, Stot_f, Etot_f, Emin=Emin_f)
    Js_f = np.array([build_J_red_ring(arc_lengths, S, E, a_f, b_f, c_f) for S, E, _ in vs_f])

    # Get P_orig
    dim = len(Js_f[0])
    J0 = np.mean(Js_f, axis=0)
    P0 = solve_continuous_lyapunov(J0.T, -np.eye(dim))
    P0 = 0.5 * (P0 + P0.T)
    av_0 = float(np.max(np.linalg.eigvalsh(P0 @ Js_f + np.transpose(Js_f, (0, 2, 1)) @ P0)))
    if av_0 < -1e-9:
        P_f = P0
    else:
        # Use whitened L-BFGS to find P
        from scipy.optimize import minimize
        R = cholesky(P0, lower=False)
        Rinv = np.linalg.inv(R)
        Jhat = R[None, :, :] @ Js_f @ Rinv[None, :, :]
        Jscale = float(np.median(np.linalg.norm(Jhat, axis=(1, 2))))
        Jn = Jhat / Jscale
        JnT = np.transpose(Jn, (0, 2, 1))
        idx_i, idx_j = np.triu_indices(dim)
        diag_mask = idx_i == idx_j
        def unpack(th):
            P = np.zeros((dim, dim)); P[idx_i, idx_j] = th; P[idx_j, idx_i] = th; return P
        def pack(M):
            g = 2.0 * M[idx_i, idx_j]; g[diag_mask] = M[idx_i[diag_mask], idx_j[diag_mask]]; return g
        Id = np.eye(dim)
        theta = pack(Id)
        for beta in [5.0, 25.0, 100.0, 400.0, 1500.0]:
            def fg(th):
                P = unpack(th); trP = float(np.trace(P)); Pn = P * (dim / trP)
                A0 = 1e-5 * Id - Pn; Av = Pn @ Jn + JnT @ Pn
                e0, V0 = np.linalg.eigh(A0); ev, Vv = np.linalg.eigh(Av)
                m = max(float(np.max(e0)), float(np.max(ev)))
                w0 = np.exp(beta * (e0 - m)); wv = np.exp(beta * (ev - m)); Z = float(np.sum(w0) + np.sum(wv))
                val = m + np.log(Z) / beta + 0.01 * (trP - dim) ** 2
                G0 = (V0 * w0) @ V0.T; Gv = np.einsum("vik,vk,vjk->vij", Vv, wv, Vv)
                gPn = (-G0 + np.einsum("vij,vkj->ik", Gv, Jn) + np.einsum("vij,vjk->ik", Jn, Gv)) / Z
                gP = (dim / trP) * (gPn - (float(np.sum(gPn * Pn)) / dim) * Id) + 0.02 * (trP - dim) * Id
                return val, pack(gP)
            res = minimize(fg, theta, jac=True, method="L-BFGS-B", options={"maxiter": 600, "ftol": 1e-15})
            theta = res.x
        P_s = unpack(theta); P_s = P_s * (dim / float(np.trace(P_s)))
        P_f = R.T @ P_s @ R

    # Normalize P_f so max entry ~ 1 and rationalize cleanly
    scale = float(np.max(np.abs(P_f)))
    P_f = P_f / scale
    P_q = [[Fraction(0)] * dim for _ in range(dim)]
    for i in range(dim):
        for j in range(i, dim):
            val = Fraction(float(P_f[i, j])).limit_denominator(10**6)
            P_q[i][j] = val
            P_q[j][i] = val

    ok_P, minors_P = sylvester_spd_exact(P_q)
    assert ok_P, f"{name}: rationalized P not SPD!"

    # Enumerate exact rational vertices!
    m = len(arc_lengths)
    n = sum(arc_lengths)
    enz_of = []
    for j, kj in enumerate(arc_lengths):
        enz_of.extend([j] * kj)
    Emin_q = [Fraction(0)] * m if Emin_q is None else Emin_q
    Ecap_q = [Etot_q[j] - Emin_q[j] for j in range(m)]
    verts_q = []
    if Stot_q < min(Ecap_q):
        for i in range(n):
            S = [Fraction(0)] * n; S[i] = Stot_q
            verts_q.append((S, list(Etot_q)))
        for i in range(n):
            E = list(Etot_q); E[enz_of[i]] -= Stot_q
            verts_q.append(([Fraction(0)] * n, E))
    elif Stot_q > sum(Ecap_q):
        from itertools import product
        arc_choices = []
        idx = 0
        for j, kj in enumerate(arc_lengths):
            choices = [(j, -1, Fraction(0))]
            for l in range(kj):
                choices.append((j, idx + l, Ecap_q[j]))
            arc_choices.append(choices)
            idx += kj
        for combo in product(*arc_choices):
            C_sum = Fraction(0)
            E = list(Etot_q)
            for j, c_idx, amt in combo:
                if c_idx >= 0:
                    C_sum += amt
                    E[j] -= amt
            Srem = Stot_q - C_sum
            for s_idx in range(n):
                S = [Fraction(0)] * n; S[s_idx] = Srem
                verts_q.append((S, E))
    else:
        raise NotImplementedError("Only Case B and Case A shrunk supported in exact vertex builder")

    # Verify -(P J_v + J_v^T P) > 0 at EVERY exact rational vertex!
    for v_idx, (S_q, E_q) in enumerate(verts_q):
        J_q = build_J_red_fmpq(arc_lengths, S_q, E_q, a_q, b_q, c_q)
        # Compute M_q = -(P_q J_q + J_q^T P_q)
        M_q = [
            [
                -sum(P_q[i][k] * J_q[k][j] + J_q[k][i] * P_q[k][j] for k in range(dim))
                for j in range(dim)
            ]
            for i in range(dim)
        ]
        ok_v, _ = sylvester_spd_exact(M_q)
        assert ok_v, f"{name}: vertex {v_idx} failed exact Sylvester SPD!"

    print(f"  [T2 EXACT GAS] {name}: P SPD & -(P J_v + J_v^T P) SPD verified at ALL {len(verts_q)} rational vertices!")
    return {
        "name": name,
        "tier": "T2",
        "n_vertices": len(verts_q),
        "a": [str(x) for x in a_q],
        "b": [str(x) for x in b_q],
        "c": [str(x) for x in c_q],
        "Stot": str(Stot_q),
        "Etot": [str(x) for x in Etot_q],
        "Emin": [str(x) for x in Emin_q],
        "P_matrix": [[str(x) for x in row] for row in P_q],
        "P_leading_minors": minors_P,
    }


def certify_switching_arb_T1(name, arc_lengths, a_q, b_q, c_q, S1_q, E1_q, S2_q, E2_q, tau1_q, tau2_q, dps=120):
    """T1 Arb certification (120 digits) that:
    1. m1, m2 are strictly positive interior states in P^o (S_i > 0, E_j > 0, C_i > 0 implied).
    2. J_red(m1) and J_red(m2) are strictly Hurwitz (max Re < 0 in acb_mat.eig).
    3. M = exp(tau2*J2) * exp(tau1*J1) has an eigenvalue with |mu| > 1 (and real < -1 via IVT sign change of det(lam*I - M)).
    """
    ctx.dps = dps
    n = sum(arc_lengths)
    dim = 2 * n - 1
    assert all(x > 0 for x in S1_q) and all(x > 0 for x in E1_q)
    assert all(x > 0 for x in S2_q) and all(x > 0 for x in E2_q)

    J1_q = build_J_red_fmpq(arc_lengths, S1_q, E1_q, a_q, b_q, c_q)
    J2_q = build_J_red_fmpq(arc_lengths, S2_q, E2_q, a_q, b_q, c_q)

    def to_arb_mat(Mq):
        return arb_mat([[arb(fmpq_from_frac(Mq[i][j])) for j in range(dim)] for i in range(dim)])

    J1_a = to_arb_mat(J1_q)
    J2_a = to_arb_mat(J2_q)

    def max_real_eig(Ja):
        evals = acb_mat(Ja).eig(multiple=True)
        reals = [e.real for e in evals]
        assert all(r < 0 for r in reals), f"Non-Hurwitz eigenvalue ball: {reals}"
        return max(float(r.mid()) for r in reals)

    mr1 = max_real_eig(J1_a)
    mr2 = max_real_eig(J2_a)

    t1_a = arb(fmpq_from_frac(tau1_q))
    t2_a = arb(fmpq_from_frac(tau2_q))
    M_a = (t2_a * J2_a).exp() * (t1_a * J1_a).exp()
    evals_M = acb_mat(M_a).eig(multiple=True)
    evals_sorted = sorted(evals_M, key=lambda z: -abs(complex(z.real.mid(), z.imag.mid())))
    top_e = evals_sorted[0]
    rho_arb = abs(top_e)
    assert rho_arb > 1, f"Arb rho not > 1: {rho_arb}"

    # Also prove real eigenvalue < -1 (or > +1) via sign change of det(lam*I - M)
    top_mid = complex(top_e.real.mid(), top_e.imag.mid())
    real_neg_certified = False
    lam_left = None
    I_a = arb_mat([[arb(1 if i == j else 0) for j in range(dim)] for i in range(dim)])
    if top_mid.real < -1.0 and abs(top_mid.imag) < 1e-8:
        d_m1 = (arb(-1) * I_a - M_a).det()
        R_val = int(np.ceil(abs(top_mid.real) + 2.0))
        d_mR = (arb(-R_val) * I_a - M_a).det()
        if (d_m1 > 0 and d_mR < 0) or (d_m1 < 0 and d_mR > 0):
            real_neg_certified = True
            lam_left = -R_val

    print(f"  [T1 ARB SWITCH] {name}: maxRe(J1)={mr1:.3e}, maxRe(J2)={mr2:.3e}, rho(M)={float(rho_arb.mid()):.6f} +/- {float(rho_arb.rad()):.2e} (real<-1 IVT={real_neg_certified}, [{lam_left},-1])")
    return {
        "name": name,
        "tier": "T1",
        "dps": dps,
        "dim": dim,
        "a": [str(x) for x in a_q],
        "b": [str(x) for x in b_q],
        "c": [str(x) for x in c_q],
        "S1": [str(x) for x in S1_q],
        "E1": [str(x) for x in E1_q],
        "S2": [str(x) for x in S2_q],
        "E2": [str(x) for x in E2_q],
        "tau1": str(tau1_q),
        "tau2": str(tau2_q),
        "max_Re_J1": mr1,
        "max_Re_J2": mr2,
        "rho_M_arb": str(rho_arb),
        "real_eig_less_than_minus1_ivt": real_neg_certified,
        "ivt_interval": [lam_left, -1] if real_neg_certified else None,
    }


def run_ode_hunt_on_hits():
    """Run stiff Radau ODE multistarts on ALL switching-instability hits from survey_7d_11d.json (plus HIT #29)."""
    survey_path = DATA_DIR / "survey_7d_11d.json"
    if not survey_path.exists():
        print("survey_7d_11d.json not found yet; skipping ODE hunt.")
        return []
    with open(survey_path) as f:
        data = json.load(f)

    hits = []
    for rec in data["suite_b"]:
        if rec["rho_switch"] > 1.0001:
            hits.append(("7D_suiteB", rec))
    for rec in data["suite_c"]:
        if rec["rho_switch"] > 1.0001:
            hits.append(("11D_suiteC", rec))

    print(f"\n=== Stiff Radau ODE Periodic-Orbit Hunt across {len(hits)} switching hits ===")
    rng = np.random.default_rng(777)
    ode_results = []
    for label, rec in hits:
        arc = [2, 2] if label.startswith("7D") else [2, 2, 2]
        n = sum(arc)
        m = len(arc)
        dim = 2 * n - 1
        a = np.array(rec["a"]); b = np.array(rec["b"]); c = np.array(rec["c"])
        Stot = float(rec["Stot"]); Etot = np.array(rec["Etot"])
        enz_of = []
        for j, kj in enumerate(arc):
            enz_of.extend([j] * kj)

        def rhs(t, y):
            S = list(y[: n - 1])
            C = list(y[n - 1 :])
            S.append(Stot - sum(S) - sum(C))
            E = [Etot[j] - sum(C[i] for i in range(n) if enz_of[i] == j) for j in range(m)]
            dS = np.zeros(n); dC = np.zeros(n)
            for i in range(n):
                j = enz_of[i]
                bind = a[i] * S[i] * E[j] - b[i] * C[i]
                cat = c[i] * C[i]
                dS[i] -= bind
                dC[i] += bind - cat
                dS[(i + 1) % n] += cat
            return np.concatenate([dS[: n - 1], dC])

        def jac(t, y):
            S = list(y[: n - 1]); C = list(y[n - 1 :])
            S.append(Stot - sum(S) - sum(C))
            E = [Etot[j] - sum(C[i] for i in range(n) if enz_of[i] == j) for j in range(m)]
            return build_J_red_ring(arc, S, E, a, b, c)

        ends = []
        late_amps = []
        for s_k in range(4):
            C0 = np.zeros(n)
            idx = 0
            for j, kj in enumerate(arc):
                w = rng.dirichlet([0.5] * (kj + 1))
                C0[idx : idx + kj] = w[:kj] * min(Etot[j], 0.4 * Stot / m)
                idx += kj
            S0 = rng.dirichlet([0.3] * n) * (Stot - np.sum(C0))
            y0 = np.concatenate([S0[: n - 1], C0])
            sol = solve_ivp(rhs, [0, 5e4], y0, method="Radau", jac=jac, rtol=1e-9, atol=1e-11)
            sol2 = solve_ivp(rhs, [0, 5e3], sol.y[:, -1], method="Radau", jac=jac, rtol=1e-9, atol=1e-11)
            ends.append(sol2.y[:, -1])
            late_amps.append(float(np.max(np.ptp(sol2.y, axis=1))))
        spread = max(float(np.linalg.norm(ends[k] - ends[0])) for k in range(1, 4))
        max_amp = max(late_amps)
        print(f"  {label} idx={rec['idx']:2d} (rho_sw={rec['rho_switch']:.3f}): spread_end={spread:.3e}, max_late_amp={max_amp:.3e}")
        ode_results.append({"label": label, "idx": rec["idx"], "rho_switch": rec["rho_switch"], "spread_end": spread, "max_late_amp": max_amp})
    return ode_results


if __name__ == "__main__":
    t0 = time.time()
    print("=== 1. Exact T2 Rational Full-7D GAS Certificates ===")
    t2_gas_certs = []

    # (a) Wave 6B G_w-obstruction rates in Case B (Stot = 36 < min(Ktot, Ftot) ~ 73.03)
    with open(PROJECT / "search/quadrant_gas_proof/data/gw_obstruction_T2.json") as f:
        gw = json.load(f)
    ag_q = [Fraction(s) for s in gw["a"]]
    bg_q = [Fraction(s) for s in gw["b"]]
    cg_q = [Fraction(s) for s in gw["c"]]
    Etot_g_q = [Fraction(gw["tot"][1]), Fraction(gw["tot"][2])]
    t2_gas_certs.append(
        certify_exact_T2_gas("gw_obstruct_CaseB_Stot36", [2, 2], ag_q, bg_q, cg_q, Fraction(36), Etot_g_q)
    )

    # (b) Clean ordered 2+2 Case B with b=0 and with b>0
    t2_gas_certs.append(
        certify_exact_T2_gas(
            "ordered_22_CaseB_b0", [2, 2],
            [Fraction(1), Fraction(2), Fraction(3, 2), Fraction(1)],
            [Fraction(0)] * 4,
            [Fraction(3), Fraction(1), Fraction(2), Fraction(1)],
            Fraction(1, 2), [Fraction(1), Fraction(1)],
        )
    )
    # (c) Substrate-rich Case A (Stot = 3 > Ktot + Ftot = 2!) on forward-invariant absorbing polytope K_abs, F_abs!
    # With a_i = 1/4, b_i = 1, c = [2, 1, 3, 1], Stot = 3, Ktot = 1, Ftot = 1:
    # K_abs = min(b1+c1, b2+c2)*Ktot / (max(a1,a2)*Stot + min(b1+c1, b2+c2)) = 2*1 / (0.25*3 + 2) = 8/11 -> take safe Kmin = 7/10 < 8/11
    # F_abs = min(b3+c3, b4+c4)*Ftot / (max(a3,a4)*Stot + min(b3+c3, b4+c4)) = 2*1 / (0.25*3 + 2) = 8/11 -> take safe Fmin = 7/10 < 8/11
    t2_gas_certs.append(
        certify_exact_T2_gas(
            "ordered_22_SubRich_absorbing_Kabs", [2, 2],
            [Fraction(1, 4)] * 4,
            [Fraction(1)] * 4,
            [Fraction(2), Fraction(1), Fraction(3), Fraction(1)],
            Fraction(3), [Fraction(1), Fraction(1)],
            Emin_q=[Fraction(7, 10), Fraction(7, 10)],
        )
    )

    print("\n=== 2. T1 Arb Certificates of Switched-System Instability ===")
    t1_sw_certs = []
    # Witness 1: b > 0 interior ordered 2+2 (from HIT #12 rationalized)
    a_h12 = [Fraction(1161, 100), Fraction(367, 100), Fraction(3349, 100), Fraction(32, 1000)]
    b_h12 = [Fraction(1045, 100), Fraction(46, 1000), Fraction(101, 1000), Fraction(816, 100)]
    c_h12 = [Fraction(849, 100), Fraction(17, 100), Fraction(1838, 100), Fraction(159, 100)]
    # Stot = 61.5, Ktot = 0.16, Ftot = 4.65.
    # m1 strictly interior: C=[1e-4, 1e-4, 1e-4, 1e-4], S=[61.4, 0.03, 0.03, 0.0396], K=0.1598, F=4.6498
    # m2 strictly interior: C=[1e-4, 0.1597, 1e-4, 1e-4], S=[61.3, 0.01, 0.01, 0.0299], K=0.0002, F=4.6498
    t1_sw_certs.append(
        certify_switching_arb_T1(
            "7D_ordered_22_reversible_HIT12", [2, 2], a_h12, b_h12, c_h12,
            [Fraction(614, 10), Fraction(3, 100), Fraction(3, 100), Fraction(396, 10000)],
            [Fraction(1598, 10000), Fraction(46498, 10000)],
            [Fraction(613, 10), Fraction(1, 100), Fraction(1, 100), Fraction(299, 10000)],
            [Fraction(2, 10000), Fraction(46498, 10000)],
            Fraction(68, 100), Fraction(1224, 100),
        )
    )
    # Witness 2: b = 0 interior ordered 2+2 (from HIT #0 rationalized)
    a_h0 = [Fraction(226, 1000), Fraction(82, 100), Fraction(596, 1000), Fraction(5513, 1000)]
    b_h0 = [Fraction(0)] * 4
    c_h0 = [Fraction(10476, 1000), Fraction(797, 1000), Fraction(9025, 1000), Fraction(336, 1000)]
    # Stot = 32.72, Ktot = 1.244, Ftot = 0.175
    t1_sw_certs.append(
        certify_switching_arb_T1(
            "7D_ordered_22_irreversible_HIT0", [2, 2], a_h0, b_h0, c_h0,
            [Fraction(327, 10), Fraction(6, 1000), Fraction(6, 1000), Fraction(76, 10000)],
            [Fraction(12438, 10000), Fraction(1748, 10000)],
            [Fraction(6, 1000), Fraction(6, 1000), Fraction(3253, 100), Fraction(7, 1000)],
            [Fraction(12438, 10000), Fraction(2, 10000)],
            Fraction(150, 100), Fraction(942, 100),
        )
    )

    # Also certify top switching hit from survey_7d_11d.json (e.g. lowest rho_K*rho_F hit in Suite B, and any 11D hit!)
    if (DATA_DIR / "survey_7d_11d.json").exists():
        with open(DATA_DIR / "survey_7d_11d.json") as f:
            sdata = json.load(f)
        # Find smallest rho_K * rho_F hit in Suite B
        sb_hits = sorted([r for r in sdata["suite_b"] if r["rho_switch"] > 1.0001], key=lambda r: r["rho_K"] * r["rho_F"])
        if sb_hits:
            rec = sb_hits[0]
            print(f"  Smallest rho_K*rho_F Suite B hit: idx={rec['idx']}, rho_K={rec['rho_K']:.3f}, rho_F={rec['rho_F']:.3f}, rho_sw={rec['rho_switch']:.4f}")
            vs = enumerate_vertices_ring([2, 2], rec["Stot"], rec["Etot"], Emin=rec["eps"] * np.array(rec["Etot"]))
            si = rec["sw_info"]
            S1, E1, C1 = vs[si["i"]]; S2, E2, C2 = vs[si["j"]]
            # Push strictly interior by 0.1% toward uniform interior point
            Et = np.array(rec["Etot"]); St = rec["Stot"]
            K_int = 0.5 * Et[0]; F_int = 0.5 * Et[1]
            S_int = np.full(4, 0.25 * (St - K_int - F_int))
            eps_in = 1e-3
            S1p = (1 - eps_in) * S1 + eps_in * S_int; E1p = (1 - eps_in) * E1 + eps_in * np.array([K_int, F_int])
            S2p = (1 - eps_in) * S2 + eps_in * S_int; E2p = (1 - eps_in) * E2 + eps_in * np.array([K_int, F_int])
            t1_sw_certs.append(
                certify_switching_arb_T1(
                    f"7D_SuiteB_low_rho_idx{rec['idx']}", [2, 2],
                    [Fraction(x).limit_denominator(10**6) for x in rec["a"]],
                    [Fraction(x).limit_denominator(10**6) for x in rec["b"]],
                    [Fraction(x).limit_denominator(10**6) for x in rec["c"]],
                    [Fraction(x).limit_denominator(10**6) for x in S1p],
                    [Fraction(x).limit_denominator(10**6) for x in E1p],
                    [Fraction(x).limit_denominator(10**6) for x in S2p],
                    [Fraction(x).limit_denominator(10**6) for x in E2p],
                    Fraction(si["tau1"]).limit_denominator(10**5),
                    Fraction(si["tau2"]).limit_denominator(10**5),
                )
            )
        sc_hits = sorted([r for r in sdata["suite_c"] if r["rho_switch"] > 1.0001], key=lambda r: -r["rho_switch"])
        if sc_hits:
            rec = sc_hits[0]
            vs = enumerate_vertices_ring([2, 2, 2], rec["Stot"], rec["Etot"], Emin=0.05 * np.array(rec["Etot"]))
            si = rec["sw_info"]
            S1, E1, C1 = vs[si["i"]]; S2, E2, C2 = vs[si["j"]]
            Et = np.array(rec["Etot"]); St = rec["Stot"]
            E_int = 0.5 * Et
            S_int = np.full(6, (St - np.sum(E_int)) / 6.0)
            eps_in = 1e-3
            S1p = (1 - eps_in) * S1 + eps_in * S_int; E1p = (1 - eps_in) * E1 + eps_in * E_int
            S2p = (1 - eps_in) * S2 + eps_in * S_int; E2p = (1 - eps_in) * E2 + eps_in * E_int
            t1_sw_certs.append(
                certify_switching_arb_T1(
                    f"11D_222_SuiteC_idx{rec['idx']}", [2, 2, 2],
                    [Fraction(x).limit_denominator(10**6) for x in rec["a"]],
                    [Fraction(x).limit_denominator(10**6) for x in rec["b"]],
                    [Fraction(x).limit_denominator(10**6) for x in rec["c"]],
                    [Fraction(x).limit_denominator(10**6) for x in S1p],
                    [Fraction(x).limit_denominator(10**6) for x in E1p],
                    [Fraction(x).limit_denominator(10**6) for x in S2p],
                    [Fraction(x).limit_denominator(10**6) for x in E2p],
                    Fraction(si["tau1"]).limit_denominator(10**5),
                    Fraction(si["tau2"]).limit_denominator(10**5),
                )
            )

    ode_results = run_ode_hunt_on_hits()

    out = {
        "t2_gas_certificates": t2_gas_certs,
        "t1_switching_certificates": t1_sw_certs,
        "ode_hunt_at_switching_hits": ode_results,
        "elapsed_s": time.time() - t0,
    }
    with open(DATA_DIR / "certified_T1_T2_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {DATA_DIR / 'certified_T1_T2_results.json'} in {time.time()-t0:.1f}s")
