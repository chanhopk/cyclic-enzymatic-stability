"""Wave 10B Comprehensive Survey:
1. Exact polytope vertex enumeration for 7D (2,2) and 11D (2,2,2).
2. 120 ordered 7D (2,2) parameter sets:
   - Suite A (60 sets): Enzyme-excess Case B (Stot < min(Ktot, Ftot), 8 exact vertices of closure(P))
   - Suite B (60 sets): Substrate-rich shrunk interior (Stot > min(Ktot, Ftot), K >= eps*Ktot, F >= eps*Ftot)
3. 20 ordered 11D (2,2,2) parameter sets (10 Case B, 10 shrunk substrate-rich).
For each set:
- Check common P > 0 via 3-stage whitened solver (P0 direct -> whitened L-BFGS -> whitened cutting-plane primal-dual LP).
- Search for switched-system instability rho(expm(tau2*J2) @ expm(tau1*J1)) > 1 over vertices!
"""
import json
import time
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov, cholesky
from scipy.optimize import minimize, linprog

OUT_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_J_red_ring(arc_lengths, S, E, a, b, c):
    """Exact (2n-1)x(2n-1) reduced Jacobian for arbitrary contiguous ring (k_1,...,k_m)
    in coordinates (S_1..S_{n-1}, C_1..C_n).
    """
    m = len(arc_lengths)
    n = sum(arc_lengths)
    dim = 2 * n - 1
    enz_of = []
    for j, kj in enumerate(arc_lengths):
        enz_of.extend([j] * kj)

    # Full (2n+m) Jacobian J_full acting on (S_0..S_{n-1}, E_0..E_{m-1}, C_0..C_{n-1})
    Ntot = 2 * n + m
    Jfull = np.zeros((Ntot, Ntot), dtype=float)
    for i in range(n):
        j = enz_of[i]
        e_col = n + j
        c_col = n + m + i
        ri = a[i] * E[j]
        qi = a[i] * S[i]
        # dS_i
        Jfull[i, i] -= ri
        Jfull[i, e_col] -= qi
        Jfull[i, c_col] += b[i]
        # dE_j
        Jfull[e_col, i] -= ri
        Jfull[e_col, e_col] -= qi
        Jfull[e_col, c_col] += b[i] + c[i]
        # dC_i
        Jfull[c_col, i] += ri
        Jfull[c_col, e_col] += qi
        Jfull[c_col, c_col] -= b[i] + c[i]
        # dS_{i+1}
        Jfull[(i + 1) % n, c_col] += c[i]

    # L: (2n+m) x (2n-1) mapping (S_0..S_{n-2}, C_0..C_{n-1}) -> full state perturbations
    L = np.zeros((Ntot, dim), dtype=float)
    for i in range(n - 1):
        L[i, i] = 1.0
        L[n - 1, i] = -1.0  # dS_{n-1}
    for i in range(n):
        L[n - 1, (n - 1) + i] = -1.0  # dS_{n-1}
        L[n + m + i, (n - 1) + i] = 1.0  # dC_i
        j = enz_of[i]
        L[n + j, (n - 1) + i] = -1.0  # dE_j

    P = np.zeros((dim, Ntot), dtype=float)
    for i in range(n - 1):
        P[i, i] = 1.0
    for i in range(n):
        P[(n - 1) + i, n + m + i] = 1.0
    return P @ Jfull @ L


def enumerate_vertices_ring(arc_lengths, Stot, Etot, Emin=None):
    """Exact vertex enumeration of shrunk polytope {S>=0, C>=0, E>=Emin, conservation laws}.
    For Case B (Stot < min(Etot) and Emin=0), there are exact 2*n vertices:
      - n vertices with S_i = Stot, C = 0, E = Etot
      - n vertices with S = 0, C_i = Stot, E_{g(i)} = Etot[g(i)] - Stot
    For general 7D (2,2), enumerates exact 4D C-polytope vertices via 4x4 active constraints.
    For general 11D (2,2,2), when sum(Etot - Emin) < Stot, exact Cartesian product of
    n substrate choices x prod_j (kj+1) enzyme choices = n * 3^m vertices!
    """
    m = len(arc_lengths)
    n = sum(arc_lengths)
    if Emin is None:
        Emin = np.zeros(m, dtype=float)
    Ecap = np.asarray(Etot, dtype=float) - np.asarray(Emin, dtype=float)
    assert np.all(Ecap >= -1e-12)

    enz_of = []
    for j, kj in enumerate(arc_lengths):
        enz_of.extend([j] * kj)

    # Fast exact branch 1: Stot < min(Ecap) -> 2n vertices
    if Stot < float(np.min(Ecap)) - 1e-12:
        verts = []
        for i in range(n):
            S = np.zeros(n)
            S[i] = Stot
            verts.append((S, np.array(Etot, dtype=float), np.zeros(n)))
        for i in range(n):
            C = np.zeros(n)
            C[i] = Stot
            E = np.array(Etot, dtype=float)
            E[enz_of[i]] -= Stot
            verts.append((np.zeros(n), E, C))
        return verts

    # Fast exact branch 2: Stot > sum(Ecap) -> n * prod(kj + 1) vertices
    if Stot > float(np.sum(Ecap)) + 1e-12:
        from itertools import product
        arc_choices = []
        idx = 0
        for j, kj in enumerate(arc_lengths):
            choices = [(j, -1, 0.0)]  # E_j = Etot_j (all C=0 in arc j)
            for l in range(kj):
                choices.append((j, idx + l, Ecap[j]))
            arc_choices.append(choices)
            idx += kj
        verts = []
        for combo in product(*arc_choices):
            C = np.zeros(n)
            E = np.array(Etot, dtype=float)
            for j, c_idx, amt in combo:
                if c_idx >= 0:
                    C[c_idx] = amt
                    E[j] -= amt
            Srem = Stot - float(np.sum(C))
            for s_idx in range(n):
                S = np.zeros(n)
                S[s_idx] = Srem
                verts.append((S, E, C))
        return verts

    # General 4D case for n=4 (2,2) via active-set combinations
    if n == 4:
        A = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [1, 1, 1, 1],
        ], dtype=float)
        rhs = np.array([0.0, 0.0, 0.0, 0.0, Ecap[0], Ecap[1], Stot], dtype=float)
        C_verts = []
        for idx in combinations(range(7), 4):
            M = A[list(idx)]
            if abs(np.linalg.det(M)) < 1e-12:
                continue
            sol = np.linalg.solve(M, rhs[list(idx)])
            if (
                np.all(sol >= -1e-11)
                and sol[0] + sol[1] <= Ecap[0] + 1e-11
                and sol[2] + sol[3] <= Ecap[1] + 1e-11
                and np.sum(sol) <= Stot + 1e-11
            ):
                sol = np.maximum(sol, 0.0)
                if not any(np.linalg.norm(sol - v) < 1e-9 for v in C_verts):
                    C_verts.append(sol)
        verts = []
        for C in C_verts:
            E = np.array([Etot[0] - (C[0] + C[1]), Etot[1] - (C[2] + C[3])], dtype=float)
            Srem = Stot - float(np.sum(C))
            if Srem > 1e-11:
                for s_idx in range(4):
                    S = np.zeros(4)
                    S[s_idx] = Srem
                    verts.append((S, E, C))
            else:
                verts.append((np.zeros(4), E, C))
        return verts
    raise NotImplementedError("Intermediate Stot for n > 4 not needed here")


def solve_common_P_3stage(Js, run_lp_dual=True, lp_max_iter=450):
    """3-stage whitened solver for common P > 0 across vertices Js:
    Stage 1: Direct Lyapunov matrix P0 of mean Jacobian J0.
    Stage 2: Trace-normalized whitened L-BFGS SDP solver.
    Stage 3: Whitened cutting-plane primal-dual LP (returns dual certificate Z_v if infeasible!).
    Returns (status, info_dict) where status in {'FEASIBLE_P0', 'FEASIBLE_LBFGS', 'FEASIBLE_LP', 'INFEASIBLE_DUAL', 'UNRESOLVED'}.
    """
    Js = np.asarray(Js, dtype=float)
    V, dim, _ = Js.shape
    J0 = np.mean(Js, axis=0)
    try:
        P0 = solve_continuous_lyapunov(J0.T, -np.eye(dim))
        P0 = 0.5 * (P0 + P0.T)
        R = cholesky(P0, lower=False)
        Rinv = np.linalg.inv(R)
    except Exception as exc:
        return "UNRESOLVED", {"err": f"lyap_whitening_failed: {exc}"}

    Jhat = R[None, :, :] @ Js @ Rinv[None, :, :]
    JhatT = np.transpose(Jhat, (0, 2, 1))

    # Stage 1: Phat = I
    av_I = float(np.max(np.linalg.eigvalsh(Jhat + JhatT)))
    if av_I < -1e-11:
        return "FEASIBLE_P0", {"method": "P0", "max_eig_hat": av_I, "cond_P": float(np.linalg.cond(P0))}

    # Stage 2: Trace-normalized whitened L-BFGS
    idx_i, idx_j = np.triu_indices(dim)
    diag_mask = idx_i == idx_j

    def unpack(th):
        P = np.zeros((dim, dim), dtype=float)
        P[idx_i, idx_j] = th
        P[idx_j, idx_i] = th
        return P

    def pack(M):
        g = 2.0 * M[idx_i, idx_j]
        g[diag_mask] = M[idx_i[diag_mask], idx_j[diag_mask]]
        return g

    Jscale = float(np.median(np.linalg.norm(Jhat, axis=(1, 2))))
    Jn = Jhat / Jscale
    JnT = JhatT / Jscale
    Id = np.eye(dim)
    theta = pack(Id)
    best_P_lbfgs = None

    for beta in [5.0, 25.0, 100.0, 400.0, 1500.0]:
        def fg(th):
            P = unpack(th)
            trP = float(np.trace(P))
            Pn = P * (dim / trP) if abs(trP) > 1e-3 else P
            A0 = 1e-5 * Id - Pn
            Av = Pn @ Jn + JnT @ Pn
            e0, V0 = np.linalg.eigh(A0)
            ev, Vv = np.linalg.eigh(Av)
            m = max(float(np.max(e0)), float(np.max(ev)))
            w0 = np.exp(beta * (e0 - m))
            wv = np.exp(beta * (ev - m))
            Z = float(np.sum(w0) + np.sum(wv))
            val = m + np.log(Z) / beta + 0.01 * (trP - dim) ** 2
            G0 = (V0 * w0) @ V0.T
            Gv = np.einsum("vik,vk,vjk->vij", Vv, wv, Vv)
            gPn = (-G0 + np.einsum("vij,vkj->ik", Gv, Jn) + np.einsum("vij,vjk->ik", Jn, Gv)) / Z
            gP = (dim / trP) * (gPn - (float(np.sum(gPn * Pn)) / dim) * Id) + 0.02 * (trP - dim) * Id
            return val, pack(gP)

        res = minimize(fg, theta, jac=True, method="L-BFGS-B", options={"maxiter": 600, "ftol": 1e-15})
        theta = res.x
        P = unpack(theta)
        P = P * (dim / float(np.trace(P)))
        ep = float(np.min(np.linalg.eigvalsh(P)))
        av = float(np.max(np.linalg.eigvalsh(P @ Jn + JnT @ P)))
        best_P_lbfgs = P
        if ep > 1e-6 and av < -1e-7:
            P_orig = R.T @ P @ R
            # Verify directly on Js
            ep_o = float(np.min(np.linalg.eigvalsh(P_orig)))
            av_o = float(np.max(np.linalg.eigvalsh(P_orig @ Js + np.transpose(Js, (0, 2, 1)) @ P_orig)))
            if ep_o > 0 and av_o < 0:
                return "FEASIBLE_LBFGS", {"method": "LBFGS", "min_eig_P": ep_o, "max_eig_sym": av_o, "cond_P": float(np.linalg.cond(P_orig))}

    if not run_lp_dual:
        return "UNRESOLVED", {"method": "LBFGS_only", "lbfgs_ep": ep, "lbfgs_av": av}

    # Stage 3: Whitened cutting-plane primal-dual LP (seeded with L-BFGS worst eigenvectors!)
    nvars = dim * (dim + 1) // 2
    basis = []
    for k in range(nvars):
        M = np.zeros((dim, dim))
        M[idx_i[k], idx_j[k]] = 1.0
        M[idx_j[k], idx_i[k]] = 1.0
        basis.append(M)
    basis_arr = np.array(basis)  # (nvars, dim, dim)

    c_lp = np.zeros(nvars + 1)
    c_lp[-1] = -1.0
    A_eq = np.array([[np.trace(B) for B in basis] + [0.0]])
    b_eq = np.array([float(dim)])
    bounds = [(-1e3, 1e3)] * nvars + [(-5.0, 5.0)]
    A_ub = []
    b_ub = []
    cut_meta = []

    def add_P_cut(v):
        # -v^T B v + t <= 0
        row = [-float(v @ B @ v) for B in basis] + [1.0]
        A_ub.append(row)
        b_ub.append(0.0)
        cut_meta.append(("P", -1, v))

    def add_J_cut(vidx, w):
        J = Jn[vidx]
        Jw = J @ w
        # w^T (B J + J^T B) w + t <= 0 -> 2 w^T B (J w) + t <= 0
        row = [2.0 * float(w @ B @ Jw) for B in basis] + [1.0]
        A_ub.append(row)
        b_ub.append(0.0)
        cut_meta.append(("J", vidx, w))

    for i in range(dim):
        v = np.zeros(dim)
        v[i] = 1.0
        add_P_cut(v)
    # Seed from best_P_lbfgs worst eigenvectors
    if best_P_lbfgs is not None:
        ep, vp = np.linalg.eigh(best_P_lbfgs)
        add_P_cut(vp[:, 0])
        for idx in range(V):
            ej, vj = np.linalg.eigh(best_P_lbfgs @ Jn[idx] + JnT[idx] @ best_P_lbfgs)
            if ej[-1] > -1e-4:
                add_J_cut(idx, vj[:, -1])
    for idx in range(V):
        if V <= 36:
            for i in range(dim):
                w = np.zeros(dim)
                w[i] = 1.0
                add_J_cut(idx, w)

    for it in range(lp_max_iter):
        res = linprog(c_lp, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not res.success:
            return "UNRESOLVED", {"err": res.message, "it": it}
        alpha = res.x[:nvars]
        t_ub = float(res.x[nvars])
        P = np.tensordot(alpha, basis_arr, axes=(0, 0))
        P = 0.5 * (P + P.T)
        ep, vp = np.linalg.eigh(P)
        worst_p = float(ep[0])
        Avs = P @ Jn + JnT @ P
        evs, Vvs = np.linalg.eigh(Avs)
        max_per_v = evs[:, -1]
        worst_idx = int(np.argmax(max_per_v))
        worst_j = float(max_per_v[worst_idx])
        worst_v = Vvs[worst_idx, :, -1]
        gap = min(worst_p, -worst_j)
        if gap > 1e-6:
            P_orig = R.T @ P @ R
            ep_o = float(np.min(np.linalg.eigvalsh(P_orig)))
            av_o = float(np.max(np.linalg.eigvalsh(P_orig @ Js + np.transpose(Js, (0, 2, 1)) @ P_orig)))
            if ep_o > 0 and av_o < 0:
                return "FEASIBLE_LP", {"method": "LP", "it": it, "min_eig_P": ep_o, "max_eig_sym": av_o}
        if t_ub <= 1e-8:
            lam = -res.ineqlin.marginals
            Zs = [np.zeros((dim, dim)) for _ in range(V)]
            for k, (kind, vidx, vec) in enumerate(cut_meta):
                if lam[k] > 1e-12 and kind == "J":
                    Zs[vidx] += lam[k] * np.outer(vec, vec)
            S_dual = sum(Jn[v] @ Zs[v] + Zs[v] @ JnT[v] for v in range(V))
            ed = float(np.min(np.linalg.eigvalsh(S_dual)))
            return "INFEASIBLE_DUAL", {"it": it, "t_ub": t_ub, "eigmin_S_dual": ed}
        if worst_p < -worst_j:
            add_P_cut(vp[:, 0])
        else:
            add_J_cut(worst_idx, worst_v)
    return "UNRESOLVED", {"it": lp_max_iter, "t_ub": t_ub, "gap": gap}


def find_switched_instability_ring(Js, max_pairs_refine=8):
    """Search pairs (J_i, J_j) and durations (tau1, tau2) for rho(expm(tau2*J_j)@expm(tau1*J_i)) > 1."""
    V, dim, _ = Js.shape
    all_eigs = np.concatenate([np.linalg.eigvals(J) for J in Js])
    rates = np.abs(all_eigs)
    rates = rates[rates > 1e-9]
    if len(rates) == 0:
        return 1.0, None
    t_min = 0.02 / float(np.max(rates))
    t_max = min(30.0 / float(np.min(rates)), t_min * 1e7)
    taus = np.geomspace(t_min, t_max, 14)

    Es = np.zeros((V, len(taus), dim, dim))
    for v in range(V):
        for k, tau in enumerate(taus):
            Es[v, k] = expm(tau * Js[v])

    # If V is large (e.g. 162 in 11D), subsample or scan all pairs if V<=40
    pair_list = []
    if V <= 45:
        for i in range(V):
            for j in range(i + 1, V):
                pair_list.append((i, j))
    else:
        # Take diverse vertices: e.g. different S_i with same E, and different E with same S_i
        # Also include random pairs up to 400
        rng = np.random.default_rng(7)
        idxs = list(range(V))
        for i in range(0, V, max(1, V // 25)):
            for j in range(i + 1, V, max(1, V // 25)):
                pair_list.append((i, j))
        while len(pair_list) < 350:
            i, j = rng.choice(V, size=2, replace=False)
            pair_list.append((int(min(i, j)), int(max(i, j))))
        pair_list = list(set(pair_list))

    candidates = []
    for i, j in pair_list:
        M = Es[i][:, None, :, :] @ Es[j][None, :, :, :]
        norms = np.linalg.norm(M, ord=2, axis=(2, 3))
        if np.max(norms) <= 1.0 + 1e-6:
            continue
        cand = np.argwhere(norms > 1.0 + 1e-6)
        eigs = np.linalg.eigvals(M[cand[:, 0], cand[:, 1]])
        rhos = np.max(np.abs(eigs), axis=1)
        idx_max = int(np.argmax(rhos))
        rmax = float(rhos[idx_max])
        k1, k2 = cand[idx_max]
        if rmax > 1.0 + 1e-6:
            candidates.append((rmax, i, j, float(taus[k1]), float(taus[k2])))
        elif np.max(norms) > 1.1:
            k1n, k2n = np.unravel_index(int(np.argmax(norms)), norms.shape)
            candidates.append((0.1 * float(norms[k1n, k2n]), i, j, float(taus[k1n]), float(taus[k2n])))

    candidates.sort(key=lambda t: -t[0])
    best_rho = 1.0
    best_info = None
    for _, i, j, t1, t2 in candidates[:max_pairs_refine]:
        def neg_rho(log_ts):
            tau1, tau2 = np.exp(log_ts)
            if tau1 < 1e-12 or tau2 < 1e-12 or tau1 > 1e6 or tau2 > 1e6:
                return 0.0
            M = expm(tau2 * Js[j]) @ expm(tau1 * Js[i])
            return -float(np.max(np.abs(np.linalg.eigvals(M))))
        res = minimize(neg_rho, np.log([t1, t2]), method="Nelder-Mead", options={"maxiter": 300})
        r_opt = float(-res.fun)
        if r_opt > best_rho:
            best_rho = r_opt
            tau1, tau2 = np.exp(res.x)
            M_best = expm(tau2 * Js[j]) @ expm(tau1 * Js[i])
            e_best = sorted(np.linalg.eigvals(M_best), key=lambda z: -abs(z))
            best_info = {
                "i": int(i),
                "j": int(j),
                "tau1": float(tau1),
                "tau2": float(tau2),
                "top_eig": [float(e_best[0].real), float(e_best[0].imag)],
            }
    return best_rho, best_info


def run_survey():
    t0 = time.time()
    rng = np.random.default_rng(20261205)

    def sample_ordered_22(idx, mode):
        # mode in {'weak', 'moderate', 'extreme', 'parity'}
        spread = 1.5 if mode == "weak" else (3.5 if mode == "moderate" else 6.0)
        a = np.exp(rng.uniform(-spread, spread, 4))
        b = np.zeros(4) if (idx % 5 == 0) else np.exp(rng.uniform(-spread, spread, 4))
        if mode == "parity":
            rho_K, rho_F = 1.0, 1.0
        elif idx % 6 == 1:
            rho_K = 1.0 + rng.uniform(0.005, 0.1)
            rho_F = 1.0 + rng.uniform(0.005, 0.1)
        else:
            rho_K = np.exp(rng.uniform(0.0, 3.5))
            rho_F = np.exp(rng.uniform(0.0, 3.5))
        c2 = np.exp(rng.uniform(-1.5, 1.5))
        c4 = np.exp(rng.uniform(-1.5, 1.5))
        c = np.array([rho_K * c2, c2, rho_F * c4, c4])
        Etot = np.exp(rng.uniform(-1.5, 1.5, 2))
        return a, b, c, Etot, float(rho_K), float(rho_F)

    # Suite A: 60 sets in Case B (Stot = s * min(Ktot, Ftot), 8 vertices)
    print("=== Suite A: 60 ordered 7D (2,2) sets in Case B (Stot < min(Ktot, Ftot), 8 vertices) ===")
    s_grid = [0.05, 0.25, 0.5, 0.75, 0.95]
    suite_a = []
    for idx in range(60):
        mode = ["weak", "moderate", "extreme", "parity"][idx % 4]
        a, b, c, Etot, rho_K, rho_F = sample_ordered_22(idx, mode)
        s_frac = s_grid[idx // 12]
        Stot = s_frac * float(np.min(Etot))
        vs = enumerate_vertices_ring([2, 2], Stot, Etot)
        Js = np.array([build_J_red_ring([2, 2], S, E, a, b, c) for S, E, _ in vs])
        status, info = solve_common_P_3stage(Js, run_lp_dual=True, lp_max_iter=400)
        rho_sw, sw_info = find_switched_instability_ring(Js)
        suite_a.append({
            "idx": idx, "mode": mode, "s_frac": s_frac, "b0": bool(idx % 5 == 0),
            "rho_K": rho_K, "rho_F": rho_F, "n_verts": len(vs),
            "status": status, "rho_switch": float(rho_sw), "sw_info": sw_info,
            "a": a.tolist(), "b": b.tolist(), "c": c.tolist(), "Stot": float(Stot), "Etot": Etot.tolist(),
        })
    for s_frac in s_grid:
        sub = [r for r in suite_a if r["s_frac"] == s_frac]
        feas = sum(1 for r in sub if r["status"].startswith("FEASIBLE"))
        infeas = sum(1 for r in sub if r["status"] == "INFEASIBLE_DUAL")
        sw = sum(1 for r in sub if r["rho_switch"] > 1.0001)
        print(f"  s_frac={s_frac:.2f}: FEASIBLE={feas}/12, INFEASIBLE_DUAL={infeas}/12, switch_instab(rho>1)={sw}/12")

    # Suite B: 60 sets in Substrate-Rich Shrunk Interior (Stot > Ktot + Ftot, K,F >= eps*tot)
    print("\n=== Suite B: 60 ordered 7D (2,2) sets in Substrate-Rich Shrunk Interior (36 vertices) ===")
    eps_grid = [0.5, 0.1, 0.01]
    suite_b = []
    for idx in range(60):
        mode = ["weak", "moderate", "extreme", "parity"][idx % 4]
        a, b, c, Etot, rho_K, rho_F = sample_ordered_22(idx, mode)
        seq_mult = np.exp(rng.uniform(0.5, 4.0))  # 1.6x to 54x enzyme total
        Stot = seq_mult * float(np.sum(Etot))
        eps = eps_grid[idx // 20]
        vs = enumerate_vertices_ring([2, 2], Stot, Etot, Emin=eps * Etot)
        Js = np.array([build_J_red_ring([2, 2], S, E, a, b, c) for S, E, _ in vs])
        status, info = solve_common_P_3stage(Js, run_lp_dual=True, lp_max_iter=350)
        rho_sw, sw_info = find_switched_instability_ring(Js)
        suite_b.append({
            "idx": idx, "mode": mode, "eps": eps, "seq_mult": float(seq_mult), "b0": bool(idx % 5 == 0),
            "rho_K": rho_K, "rho_F": rho_F, "n_verts": len(vs),
            "status": status, "rho_switch": float(rho_sw), "sw_info": sw_info,
            "a": a.tolist(), "b": b.tolist(), "c": c.tolist(), "Stot": float(Stot), "Etot": Etot.tolist(),
        })
    for eps in eps_grid:
        sub = [r for r in suite_b if r["eps"] == eps]
        feas = sum(1 for r in sub if r["status"].startswith("FEASIBLE"))
        infeas = sum(1 for r in sub if r["status"] == "INFEASIBLE_DUAL")
        sw = sum(1 for r in sub if r["rho_switch"] > 1.0001)
        max_sw = max(r["rho_switch"] for r in sub)
        print(f"  eps={eps:.2f}: FEASIBLE={feas}/20, INFEASIBLE_DUAL={infeas}/20, switch_instab(rho>1)={sw}/20 (max_rho={max_sw:.3f})")

    # Suite C: 20 ordered 11D (2,2,2) sets (10 Case B, 10 Shrunk Substrate-Rich)
    print("\n=== Suite C: 20 ordered 11D (2,2,2) sets (12 verts Case B, 162 verts Shrunk) ===")
    suite_c = []
    for idx in range(20):
        spread = 2.0 if idx % 2 == 0 else 4.5
        a = np.exp(rng.uniform(-spread, spread, 6))
        b = np.zeros(6) if idx % 4 == 0 else np.exp(rng.uniform(-spread, spread, 6))
        rhos = np.exp(rng.uniform(0.0, 3.0, 3))
        c_even = np.exp(rng.uniform(-1.5, 1.5, 3))
        c = np.array([rhos[0] * c_even[0], c_even[0], rhos[1] * c_even[1], c_even[1], rhos[2] * c_even[2], c_even[2]])
        Etot = np.exp(rng.uniform(-1.0, 1.0, 3))
        if idx < 10:
            s_frac = 0.1 if idx < 5 else 0.5
            Stot = s_frac * float(np.min(Etot))
            vs = enumerate_vertices_ring([2, 2, 2], Stot, Etot)
            regime = f"CaseB_s={s_frac}"
        else:
            Stot = np.exp(rng.uniform(1.0, 3.5)) * float(np.sum(Etot))
            vs = enumerate_vertices_ring([2, 2, 2], Stot, Etot, Emin=0.05 * Etot)
            regime = "SubRich_eps=0.05"
        Js = np.array([build_J_red_ring([2, 2, 2], S, E, a, b, c) for S, E, _ in vs])
        # For 11D (66 SDP vars), run P0 + L-BFGS (LP dual if V<=12)
        status, info = solve_common_P_3stage(Js, run_lp_dual=(len(vs) <= 20), lp_max_iter=250)
        rho_sw, sw_info = find_switched_instability_ring(Js, max_pairs_refine=5)
        suite_c.append({
            "idx": idx, "regime": regime, "n_verts": len(vs),
            "rhos": rhos.tolist(), "b0": bool(idx % 4 == 0),
            "status": status, "rho_switch": float(rho_sw), "sw_info": sw_info,
            "a": a.tolist(), "b": b.tolist(), "c": c.tolist(), "Stot": float(Stot), "Etot": Etot.tolist(),
        })
    for reg in ["CaseB_s=0.1", "CaseB_s=0.5", "SubRich_eps=0.05"]:
        sub = [r for r in suite_c if r["regime"] == reg]
        feas = sum(1 for r in sub if r["status"].startswith("FEASIBLE"))
        infeas = sum(1 for r in sub if r["status"] == "INFEASIBLE_DUAL")
        sw = sum(1 for r in sub if r["rho_switch"] > 1.0001)
        max_sw = max(r["rho_switch"] for r in sub)
        print(f"  11D {reg:16s}: FEASIBLE={feas}/{len(sub)}, INFEASIBLE_DUAL={infeas}/{len(sub)}, switch_instab={sw}/{len(sub)} (max_rho={max_sw:.3f})")

    out = {"suite_a": suite_a, "suite_b": suite_b, "suite_c": suite_c, "elapsed_s": time.time() - t0}
    with open(OUT_DIR / "survey_7d_11d.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_DIR / 'survey_7d_11d.json'} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    run_survey()
