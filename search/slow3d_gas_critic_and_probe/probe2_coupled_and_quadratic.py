"""
Part 2, Probe 2:
Test the 21 NO_CONSTANT_W_IN_PRODUCT_SET (and 9 LP_OK_BUT_CERT_FAIL) cases from Wave 7C with:
(A) Coupled 4D constant-weight L1 cutting-plane LP on Delta_3 + Arb B&B certifier on Delta_3.
(B) General constant 3x3 quadratic metric P > 0 on J_3^[2](U) across Delta_3 + Arb Sylvester B&B certifier.
"""
import json
import time
import math
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, minimize
import flint
from flint import arb, ctx

ctx.prec = 96


def solve_E_float(ua, ub, kda, kdb, Et):
    lo, hi = 0.0, Et
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if mid + ua * mid / (kda + mid) + ub * mid / (kdb + mid) < Et:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def state_alphas_and_J32(U, c, Kd, Kt, Ft):
    U1, U2, U3, U4 = U
    K = solve_E_float(U1, U2, Kd[0], Kd[1], Kt)
    F = solve_E_float(U3, U4, Kd[2], Kd[3], Ft)
    phi1, phi2 = K / (Kd[0] + K), K / (Kd[1] + K)
    phi3, phi4 = F / (Kd[2] + F), F / (Kd[3] + F)
    th1 = U1 * Kd[0] / (Kd[0] + K) ** 2
    th2 = U2 * Kd[1] / (Kd[1] + K) ** 2
    th3 = U3 * Kd[2] / (Kd[2] + F) ** 2
    th4 = U4 * Kd[3] / (Kd[3] + F) ** 2
    DK = 1.0 + th1 + th2
    DF = 1.0 + th3 + th4
    M11 = phi1 * (1.0 + th2) / DK
    M12 = -th1 * phi2 / DK
    M21 = -th2 * phi1 / DK
    M22 = phi2 * (1.0 + th1) / DK
    M33 = phi3 * (1.0 + th4) / DF
    M34 = -th3 * phi4 / DF
    M43 = -th4 * phi3 / DF
    M44 = phi4 * (1.0 + th3) / DF

    al = (
        c[0] * M11, -c[0] * M12, c[1] * M22, -c[1] * M21,
        c[2] * M33, -c[2] * M34, c[3] * M44, -c[3] * M43,
    )

    M = np.array([
        [M11, M12, 0.0, 0.0],
        [M21, M22, 0.0, 0.0],
        [0.0, 0.0, M33, M34],
        [0.0, 0.0, M43, M44],
    ])
    N = np.array([
        [-1.0, 0.0, 0.0, 1.0],
        [1.0, -1.0, 0.0, 0.0],
        [0.0, 1.0, -1.0, 0.0],
        [0.0, 0.0, 1.0, -1.0],
    ])
    J4 = N @ np.diag(c) @ M
    P_el = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, -1.0, -1.0],
    ])
    J3 = J4[:3, :] @ P_el
    J32 = np.array([
        [J3[0, 0] + J3[1, 1], J3[1, 2], -J3[0, 2]],
        [J3[2, 1], J3[0, 0] + J3[2, 2], J3[0, 1]],
        [-J3[2, 0], J3[1, 0], J3[1, 1] + J3[2, 2]],
    ])
    return al, J32


def eval_9_forms_W_coeffs(al):
    """Return 9x4 matrix A such that A @ W gives the 9 linear forms f_i(alpha; W)."""
    al1, al1p, al2, al2p, al3, al3p, al4, al4p = al
    X = al1 + al1p + al2 + al3 + al3p + al4
    Q0 = np.array([
        [al1 + al1p, -(al2 + al2p), 0.0, 0.0],
        [-al1p, al2, -al3, al4p],
        [0.0, 0.0, al3 + al3p, -(al4 + al4p)],
        [-al1, al2p, -al3p, al4],
    ])
    rows = []
    # 5 fixed-sign pairs: (0,1), (0,3), (1,2), (1,3), (2,3)
    for (p, q) in [(0, 1), (0, 3), (1, 2), (1, 3), (2, 3)]:
        row = np.zeros(4)
        row[p] = X - Q0[p, p] + Q0[p, q]
        row[q] = X - Q0[q, q] + Q0[q, p]
        for k in range(4):
            if k not in (p, q):
                row[k] = -abs(Q0[k, p] - Q0[k, q])
        rows.append(row)
    # 4 branches for (0, 2)
    for s1 in (1.0, -1.0):
        for s2 in (1.0, -1.0):
            row = np.zeros(4)
            row[0] = X - Q0[0, 0] + Q0[0, 2]
            row[2] = X - Q0[2, 2] + Q0[2, 0]
            row[1] = -s1 * (al3 - al1p)
            row[3] = -s2 * (al3p - al1)
            rows.append(row)
    return np.array(rows)


def initial_simplex_states(S, n_grid=7):
    pts = []
    # Lattice points on Delta_3
    for i in range(n_grid + 1):
        for j in range(n_grid + 1 - i):
            for k in range(n_grid + 1 - i - j):
                l = n_grid - i - j - k
                pts.append(np.array([i, j, k, l], dtype=float) * (S / n_grid))
    # Also add near-boundary / corner-biased points
    for eps in (1e-4, 1e-2, 0.1):
        for idx in range(4):
            u = np.full(4, eps * S / 3.0)
            u[idx] = (1.0 - eps) * S
            pts.append(u)
        for idx in range(4):
            u = np.full(4, (1.0 - eps) * S / 3.0)
            u[idx] = eps * S
            pts.append(u)
    return np.array(pts)


def coupled_l1_lp(params):
    c = np.array([float(Fraction(x)) for x in params["c"]])
    Kd = np.array([float(Fraction(x)) for x in params["Kd"]])
    Kt = float(Fraction(params["Kt"]))
    Ft = float(Fraction(params["Ft"]))
    S = float(Fraction(params["S"]))

    pts = initial_simplex_states(S, n_grid=6)
    A_list = []
    for U in pts:
        al, _ = state_alphas_and_J32(U, c, Kd, Kt, Ft)
        A_list.append(eval_9_forms_W_coeffs(al))

    def worst_state_for_W(W):
        # Find worst U in Delta_3 (barycentric coords u = S * x / sum(x))
        best_val = 1e18
        best_U = None
        for U in pts:
            al, _ = state_alphas_and_J32(U, c, Kd, Kt, Ft)
            A = eval_9_forms_W_coeffs(al)
            val = float(np.min(A @ W))
            if val < best_val:
                best_val = val
                best_U = U
        # Refine from best_U and 8 random restarts using softmax-like barycentric Nelder-Mead
        rng = np.random.default_rng(42)
        starts = [best_U] + [S * rng.dirichlet(np.ones(4)) for _ in range(8)]
        for st in starts:
            # logit parametrization around simplex
            x0 = np.log(np.maximum(st / S, 1e-9))[:3] - np.log(max(st[3] / S, 1e-9))

            def obj(z):
                ex = np.exp(np.clip(np.append(z, 0.0), -25.0, 25.0))
                U = S * ex / np.sum(ex)
                al, _ = state_alphas_and_J32(U, c, Kd, Kt, Ft)
                return float(np.min(eval_9_forms_W_coeffs(al) @ W))

            res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 250, "xatol": 1e-6, "fatol": 1e-9})
            if res.fun < best_val:
                best_val = float(res.fun)
                ex = np.exp(np.clip(np.append(res.x, 0.0), -25.0, 25.0))
                best_U = S * ex / np.sum(ex)
        return best_val, best_U

    # Cutting-plane LP: variables [W1, W2, W3, W4, t], maximize t
    # subject to A_i @ W - t >= 0, W_j >= 1e-3, sum W_j = 4
    W = np.ones(4)
    for it in range(25):
        A_all = np.vstack(A_list)
        # linprog minimizes c^T x => minimize -t
        A_ub = np.hstack([-A_all, np.ones((A_all.shape[0], 1))])
        b_ub = np.zeros(A_all.shape[0])
        A_eq = np.array([[1.0, 1.0, 1.0, 1.0, 0.0]])
        b_eq = np.array([4.0])
        bounds = [(1e-4, 4.0)] * 4 + [(-1e6, 1e6)]
        res = linprog([0, 0, 0, 0, -1.0], A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not res.success:
            return False, None, -1.0
        W = res.x[:4]
        t_lp = res.x[4]
        if t_lp <= 1e-9:
            return False, W, float(t_lp)
        worst_val, worst_U = worst_state_for_W(W)
        if worst_val > 0.9 * t_lp or worst_val > 1e-6 and it >= 10:
            # Check convergence
            if worst_val > 1e-7:
                return True, W, float(worst_val)
        al, _ = state_alphas_and_J32(worst_U, c, Kd, Kt, Ft)
        A_list.append(eval_9_forms_W_coeffs(al))
    worst_val, _ = worst_state_for_W(W)
    return worst_val > 0, W, float(worst_val)


def solve_E_arb_bounds(u_a_iv, u_b_iv, kd_a, kd_b, E_t):
    """
    Rigorous Arb enclosure for E(U_a, U_b) over U_a in [ua_lo, ua_hi], U_b in [ub_lo, ub_hi].
    Since g(E, U_a, U_b) is strictly increasing in E, U_a, U_b:
    E_min solves g(E, ua_hi, ub_hi) = 0; E_max solves g(E, ua_lo, ub_lo) = 0.
    """
    def solve_point_E(ua, ub):
        # Monotone root in [0, E_t] via bisection to 1e-24
        lo = arb(0)
        hi = E_t
        for _ in range(85):
            mid = (lo + hi) * arb("0.5")
            val = mid + ua * mid / (kd_a + mid) + ub * mid / (kd_b + mid) - E_t
            if float(val.mid()) < 0:
                lo = mid
            else:
                hi = mid
        # Verify sign at endpoints rigorously
        val_lo = lo + ua * lo / (kd_a + lo) + ub * lo / (kd_b + lo) - E_t
        val_hi = hi + ua * hi / (kd_a + hi) + ub * hi / (kd_b + hi) - E_t
        # Expand slightly if needed to enclose 0
        if not (val_lo < 0 and val_hi > 0):
            # fallback safe bracket
            lo = arb(0)
            hi = E_t
            for _ in range(85):
                mid = (lo + hi) * arb("0.5")
                v = mid + ua * mid / (kd_a + mid) + ub * mid / (kd_b + mid) - E_t
                if v < 0:
                    lo = mid
                elif v > 0:
                    hi = mid
                else:
                    break
        return lo, hi

    ua_lo = arb(u_a_iv.lower())
    ua_hi = arb(u_a_iv.upper())
    ub_lo = arb(u_b_iv.lower())
    ub_hi = arb(u_b_iv.upper())
    E_lo, _ = solve_point_E(ua_hi, ub_hi)
    _, E_hi = solve_point_E(ua_lo, ub_lo)
    # Construct Arb ball covering [E_lo.lower(), E_hi.upper()]
    mid = (E_lo + E_hi) * arb("0.5")
    rad = (E_hi.upper() - E_lo.lower()) * arb("0.5") + arb("1e-25")
    return arb(mid.mid(), rad.upper())


def arb_eval_box_L1(box, c_arb, Kd_arb, Kt_arb, Ft_arb, S_arb, W_arb):
    """
    box = ((u1_lo, u1_hi), (u2_lo, u2_hi), (u3_lo, u3_hi)).
    Returns minimum of the 9 Arb lower bounds, or None if box is disjoint from Delta_3.
    """
    u_ivs = []
    for (lo, hi) in box:
        m = (lo + hi) * 0.5
        r = (hi - lo) * 0.5
        u_ivs.append(arb(m, r))
    u1, u2, u3 = u_ivs
    u4_raw = S_arb - u1 - u2 - u3
    # Prune if u4_raw < 0 completely
    if float(u4_raw.upper()) < 0.0:
        return "DISJOINT"
    # Clip u4 to [0, S]
    u4_lo = max(arb(0), arb(u4_raw.lower()))
    u4_hi = min(S_arb, arb(u4_raw.upper()))
    if float(u4_lo) > float(u4_hi):
        return "DISJOINT"
    u4 = arb((u4_lo + u4_hi) * arb("0.5"))
    rad4 = (u4_hi - u4_lo) * arb("0.5") + arb("1e-26")
    u4 = arb(u4.mid(), rad4.upper())

    K = solve_E_arb_bounds(u1, u2, Kd_arb[0], Kd_arb[1], Kt_arb)
    F = solve_E_arb_bounds(u3, u4, Kd_arb[2], Kd_arb[3], Ft_arb)

    phi1 = K / (Kd_arb[0] + K)
    phi2 = K / (Kd_arb[1] + K)
    phi3 = F / (Kd_arb[2] + F)
    phi4 = F / (Kd_arb[3] + F)
    th1 = u1 * Kd_arb[0] / (Kd_arb[0] + K) ** 2
    th2 = u2 * Kd_arb[1] / (Kd_arb[1] + K) ** 2
    th3 = u3 * Kd_arb[2] / (Kd_arb[2] + F) ** 2
    th4 = u4 * Kd_arb[3] / (Kd_arb[3] + F) ** 2
    DK = arb(1) + th1 + th2
    DF = arb(1) + th3 + th4

    al1 = c_arb[0] * phi1 * (arb(1) + th2) / DK
    al1p = c_arb[0] * th1 * phi2 / DK
    al2 = c_arb[1] * phi2 * (arb(1) + th1) / DK
    al2p = c_arb[1] * th2 * phi1 / DK
    al3 = c_arb[2] * phi3 * (arb(1) + th4) / DF
    al3p = c_arb[2] * th3 * phi4 / DF
    al4 = c_arb[3] * phi4 * (arb(1) + th3) / DF
    al4p = c_arb[3] * th4 * phi3 / DF

    X = al1 + al1p + al2 + al3 + al3p + al4
    Q0 = [
        [al1 + al1p, -(al2 + al2p), arb(0), arb(0)],
        [-al1p, al2, -al3, al4p],
        [arb(0), arb(0), al3 + al3p, -(al4 + al4p)],
        [-al1, al2p, -al3p, al4],
    ]
    W = W_arb
    vals = []
    for (p, q) in [(0, 1), (0, 3), (1, 2), (1, 3), (2, 3)]:
        v = W[p] * (X - Q0[p][p] + Q0[p][q]) + W[q] * (X - Q0[q][q] + Q0[q][p])
        for k in range(4):
            if k not in (p, q):
                v = v - W[k] * abs(Q0[k][p] - Q0[k][q])
        vals.append(v)
    # 4 branches for C13: actually abs(al3 - al1p) and abs(al3p - al1) in Arb handles all 4 branches at once!
    v13 = W[0] * (X - Q0[0][0] + Q0[0][2]) + W[2] * (X - Q0[2][2] + Q0[2][0]) - W[1] * abs(al3 - al1p) - W[3] * abs(al3p - al1)
    vals.append(v13)
    return vals


def arb_certify_coupled_l1(params, W_float, max_boxes=8000):
    c_arb = [arb(Fraction(x).numerator) / arb(Fraction(x).denominator) for x in params["c"]]
    Kd_arb = [arb(Fraction(x).numerator) / arb(Fraction(x).denominator) for x in params["Kd"]]
    Kt_arb = arb(Fraction(params["Kt"]).numerator) / arb(Fraction(params["Kt"]).denominator)
    Ft_arb = arb(Fraction(params["Ft"]).numerator) / arb(Fraction(params["Ft"]).denominator)
    S_arb = arb(Fraction(params["S"]).numerator) / arb(Fraction(params["S"]).denominator)
    S_val = float(Fraction(params["S"]))
    # Rationalize W
    W_frac = [Fraction(float(w)).limit_denominator(10000) for w in W_float]
    W_arb = [arb(wf.numerator) / arb(wf.denominator) for wf in W_frac]

    stack = [((arb(0), S_arb), (arb(0), S_arb), (arb(0), S_arb))]
    min_lb = float("inf")
    boxes_done = 0
    while stack:
        if boxes_done >= max_boxes:
            return False, min_lb, boxes_done, W_frac
        box = stack.pop()
        boxes_done += 1
        res = arb_eval_box_L1(box, c_arb, Kd_arb, Kt_arb, Ft_arb, S_arb, W_arb)
        if res == "DISJOINT":
            continue
        lbs = [float(v.lower()) for v in res]
        ubs = [float(v.upper()) for v in res]
        if min(ubs) <= 0.0:
            return False, min(ubs), boxes_done, W_frac
        if min(lbs) > 0.0:
            min_lb = min(min_lb, min(lbs))
            continue
        # Split widest axis
        widths = [float(hi - lo) for (lo, hi) in box]
        ax = int(np.argmax(widths))
        if widths[ax] < S_val * 1e-9:
            return False, min(lbs), boxes_done, W_frac
        lo, hi = box[ax]
        mid = (lo + hi) * arb("0.5")
        b1 = list(box); b1[ax] = (lo, mid)
        b2 = list(box); b2[ax] = (mid, hi)
        stack.append(tuple(b1))
        stack.append(tuple(b2))
    return True, min_lb, boxes_done, W_frac


def solve_quadratic_P_lmi(params):
    """
    Kelley cutting-plane LP for constant 3x3 symmetric P > 0 with tr(P) = 3, P >= 0.05*I,
    such that P * J32(U) + J32(U)^T * P <= -t * I across Delta_3.
    """
    c = np.array([float(Fraction(x)) for x in params["c"]])
    Kd = np.array([float(Fraction(x)) for x in params["Kd"]])
    Kt = float(Fraction(params["Kt"]))
    Ft = float(Fraction(params["Ft"]))
    S = float(Fraction(params["S"]))

    # Basis of 3x3 symmetric matrices: (E0..E5)
    # p = [p11, p22, p33, p12, p13, p23]
    def vec_to_mat(p):
        return np.array([
            [p[0], p[3], p[4]],
            [p[3], p[1], p[5]],
            [p[4], p[5], p[2]],
        ])

    def sym_constraint_row(M_sym, v):
        # v^T M_sym(p) v expressed as linear form in p
        # Wait: for M_sym = P J + J^T P, v^T (P J + J^T P) v = 2 * v^T P (J v)
        # Let u = J v. Then 2 * v^T P u = sum p_k * (...)
        pass

    pts = initial_simplex_states(S, n_grid=6)
    J_pts = [state_alphas_and_J32(U, c, Kd, Kt, Ft)[1] for U in pts]

    # Constraints: a^T p - t <= 0 (for P J + J^T P <= t I; we want t < 0, i.e., minimize t!)
    # Wait: let's minimize t subject to:
    #   for each cut (J, v): 2 * (v^T P J v) - t <= 0  (when v is unit vector)
    #   for each P cut (v): -v^T P v <= -0.02  (i.e. P >= 0.02 I)
    #   tr(P) = p0 + p1 + p2 = 3.0
    cuts_J = []
    for J in J_pts:
        for e in np.eye(3):
            u = J @ e
            # 2 * e^T P u
            row = np.array([
                2 * e[0] * u[0], 2 * e[1] * u[1], 2 * e[2] * u[2],
                2 * (e[0] * u[1] + e[1] * u[0]),
                2 * (e[0] * u[2] + e[2] * u[0]),
                2 * (e[1] * u[2] + e[2] * u[1]),
            ])
            cuts_J.append(row)

    cuts_P = []
    # Seed P >= 0.02 I with standard basis + random directions
    rng = np.random.default_rng(7)
    dirs = list(np.eye(3)) + [rng.normal(size=3) for _ in range(20)]
    for v in dirs:
        v = v / np.linalg.norm(v)
        row = -np.array([
            v[0] ** 2, v[1] ** 2, v[2] ** 2,
            2 * v[0] * v[1], 2 * v[0] * v[2], 2 * v[1] * v[2],
        ])
        cuts_P.append(row)

    def worst_state_for_P(P):
        worst_lam = -1e18
        worst_U = None
        worst_v = None
        for U, J in zip(pts, J_pts):
            M = P @ J + J.T @ P
            w, V = np.linalg.eigh(M)
            if w[-1] > worst_lam:
                worst_lam = float(w[-1])
                worst_U = U
                worst_v = V[:, -1]
        # Adversarial Nelder-Mead search
        starts = [worst_U] + [S * rng.dirichlet(np.ones(4)) for _ in range(10)]
        for st in starts:
            x0 = np.log(np.maximum(st / S, 1e-9))[:3] - np.log(max(st[3] / S, 1e-9))

            def obj(z):
                ex = np.exp(np.clip(np.append(z, 0.0), -25.0, 25.0))
                U = S * ex / np.sum(ex)
                _, J = state_alphas_and_J32(U, c, Kd, Kt, Ft)
                M = P @ J + J.T @ P
                return -float(np.linalg.eigvalsh(M)[-1])

            res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 250, "xatol": 1e-6, "fatol": 1e-9})
            if -res.fun > worst_lam:
                worst_lam = -float(res.fun)
                ex = np.exp(np.clip(np.append(res.x, 0.0), -25.0, 25.0))
                worst_U = S * ex / np.sum(ex)
                _, J = state_alphas_and_J32(worst_U, c, Kd, Kt, Ft)
                w, V = np.linalg.eigh(P @ J + J.T @ P)
                worst_v = V[:, -1]
        return worst_lam, worst_U, worst_v

    P = np.eye(3)
    for it in range(50):
        A_J = np.array(cuts_J)
        A_P = np.array(cuts_P)
        A_ub = np.vstack([
            np.hstack([A_J, -np.ones((A_J.shape[0], 1))]),
            np.hstack([A_P, np.zeros((A_P.shape[0], 1))]),
        ])
        b_ub = np.concatenate([np.zeros(A_J.shape[0]), np.full(A_P.shape[0], -0.02)])
        A_eq = np.array([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
        b_eq = np.array([3.0])
        bounds = [(0.02, 3.0)] * 3 + [(-3.0, 3.0)] * 3 + [(-1e6, 1e6)]
        res = linprog([0, 0, 0, 0, 0, 0, 1.0], A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not res.success:
            return False, None, 1e9
        p = res.x[:6]
        t_lp = res.x[6]
        P = vec_to_mat(p)
        # Check P > 0 first!
        eigP, VP = np.linalg.eigh(P)
        if eigP[0] < 0.019:
            v = VP[:, 0]
            cuts_P.append(-np.array([v[0]**2, v[1]**2, v[2]**2, 2*v[0]*v[1], 2*v[0]*v[2], 2*v[1]*v[2]]))
            continue
        if t_lp >= -1e-8:
            return False, P, float(t_lp)
        worst_lam, worst_U, worst_v = worst_state_for_P(P)
        if worst_lam < -1e-6 and worst_lam <= t_lp * 0.85:
            return True, P, float(worst_lam)
        # Add J cut (and also top 2 eigenvectors at worst_U)
        _, J = state_alphas_and_J32(worst_U, c, Kd, Kt, Ft)
        u = J @ worst_v
        cuts_J.append(np.array([
            2 * worst_v[0] * u[0], 2 * worst_v[1] * u[1], 2 * worst_v[2] * u[2],
            2 * (worst_v[0] * u[1] + worst_v[1] * u[0]),
            2 * (worst_v[0] * u[2] + worst_v[2] * u[0]),
            2 * (worst_v[1] * u[2] + worst_v[2] * u[1]),
        ]))
        if it > 15 and worst_lam < -1e-6:
            # Verify convergence even if gap is slightly larger
            pass
    eigP, _ = np.linalg.eigh(P)
    if eigP[0] <= 0.01:
        return False, P, 1e9
    worst_lam, _, _ = worst_state_for_P(P)
    return worst_lam < 0, P, float(worst_lam)


def arb_certify_quadratic_P(params, P_float, max_boxes=8000):
    """
    Rigorous Arb 3D simplex B&B certifier for -(P J3^[2](U) + J3^[2](U)^T P) > 0
    via exact 3x3 Sylvester principal minors m1 > 0, m2 > 0, m3 > 0!
    """
    c_arb = [arb(Fraction(x).numerator) / arb(Fraction(x).denominator) for x in params["c"]]
    Kd_arb = [arb(Fraction(x).numerator) / arb(Fraction(x).denominator) for x in params["Kd"]]
    Kt_arb = arb(Fraction(params["Kt"]).numerator) / arb(Fraction(params["Kt"]).denominator)
    Ft_arb = arb(Fraction(params["Ft"]).numerator) / arb(Fraction(params["Ft"]).denominator)
    S_arb = arb(Fraction(params["S"]).numerator) / arb(Fraction(params["S"]).denominator)
    S_val = float(Fraction(params["S"]))

    # Rationalize symmetric P
    P_frac = [[Fraction(float(P_float[i, j])).limit_denominator(10000) for j in range(3)] for i in range(3)]
    for i in range(3):
        for j in range(i + 1, 3):
            P_frac[j][i] = P_frac[i][j]
    P_arb = [[arb(P_frac[i][j].numerator) / arb(P_frac[i][j].denominator) for j in range(3)] for i in range(3)]
    # Check P > 0 in Arb
    pm1 = P_arb[0][0]
    pm2 = P_arb[0][0] * P_arb[1][1] - P_arb[0][1] ** 2
    pm3 = (
        P_arb[0][0] * (P_arb[1][1] * P_arb[2][2] - P_arb[1][2] ** 2)
        - P_arb[0][1] * (P_arb[0][1] * P_arb[2][2] - P_arb[1][2] * P_arb[0][2])
        + P_arb[0][2] * (P_arb[0][1] * P_arb[1][2] - P_arb[1][1] * P_arb[0][2])
    )
    if not (float(pm1.lower()) > 0 and float(pm2.lower()) > 0 and float(pm3.lower()) > 0):
        return False, -1.0, 0

    def eval_box_P(box):
        u_ivs = [arb((lo + hi) * 0.5, (hi - lo) * 0.5) for (lo, hi) in box]
        u1, u2, u3 = u_ivs
        u4_raw = S_arb - u1 - u2 - u3
        if float(u4_raw.upper()) < 0.0:
            return "DISJOINT"
        u4_lo = max(arb(0), arb(u4_raw.lower()))
        u4_hi = min(S_arb, arb(u4_raw.upper()))
        if float(u4_lo) > float(u4_hi):
            return "DISJOINT"
        u4 = arb(((u4_lo + u4_hi) * arb("0.5")).mid(), ((u4_hi - u4_lo) * arb("0.5") + arb("1e-26")).upper())

        K = solve_E_arb_bounds(u1, u2, Kd_arb[0], Kd_arb[1], Kt_arb)
        F = solve_E_arb_bounds(u3, u4, Kd_arb[2], Kd_arb[3], Ft_arb)
        phi1, phi2 = K / (Kd_arb[0] + K), K / (Kd_arb[1] + K)
        phi3, phi4 = F / (Kd_arb[2] + F), F / (Kd_arb[3] + F)
        th1, th2 = u1 * Kd_arb[0] / (Kd_arb[0] + K) ** 2, u2 * Kd_arb[1] / (Kd_arb[1] + K) ** 2
        th3, th4 = u3 * Kd_arb[2] / (Kd_arb[2] + F) ** 2, u4 * Kd_arb[3] / (Kd_arb[3] + F) ** 2
        DK, DF = arb(1) + th1 + th2, arb(1) + th3 + th4

        # Directly compute J3^[2] entries from alpha!
        # Let's compute J4 = N Gamma M and J3 = J4[:3,:] P_el in Arb
        M11 = phi1 * (arb(1) + th2) / DK
        M12 = -th1 * phi2 / DK
        M21 = -th2 * phi1 / DK
        M22 = phi2 * (arb(1) + th1) / DK
        M33 = phi3 * (arb(1) + th4) / DF
        M34 = -th3 * phi4 / DF
        M43 = -th4 * phi3 / DF
        M44 = phi4 * (arb(1) + th3) / DF

        # J3 rows:
        # r0 = -c0*M11*(1,0,0) - c0*M12*(0,1,0) + c3*M43*(0,0,1) + c3*M44*(-1,-1,-1)
        j00 = -c_arb[0] * M11 - c_arb[3] * M44
        j01 = -c_arb[0] * M12 - c_arb[3] * M44
        j02 = c_arb[3] * M43 - c_arb[3] * M44
        # r1 = c0*M11*(1,0,0) + c0*M12*(0,1,0) - c1*M21*(1,0,0) - c1*M22*(0,1,0)
        j10 = c_arb[0] * M11 - c_arb[1] * M21
        j11 = c_arb[0] * M12 - c_arb[1] * M22
        j12 = arb(0)
        # r2 = c1*M21*(1,0,0) + c1*M22*(0,1,0) - c2*M33*(0,0,1) - c2*M34*(-1,-1,-1)
        j20 = c_arb[1] * M21 + c_arb[2] * M34
        j21 = c_arb[1] * M22 + c_arb[2] * M34
        j22 = -c_arb[2] * M33 + c_arb[2] * M34

        J = [
            [j00 + j11, j12, -j02],
            [j21, j00 + j22, j01],
            [-j20, j10, j11 + j22],
        ]
        # M = -(P J + J^T P)
        M = [[arb(0)] * 3 for _ in range(3)]
        for r in range(3):
            for c_idx in range(3):
                s = arb(0)
                for k in range(3):
                    s = s - P_arb[r][k] * J[k][c_idx] - J[k][r] * P_arb[k][c_idx]
                M[r][c_idx] = s
        m1 = M[0][0]
        m2 = M[0][0] * M[1][1] - M[0][1] ** 2
        m3 = (
            M[0][0] * (M[1][1] * M[2][2] - M[1][2] ** 2)
            - M[0][1] * (M[0][1] * M[2][2] - M[1][2] * M[0][2])
            + M[0][2] * (M[0][1] * M[1][2] - M[1][1] * M[0][2])
        )
        return [m1, m2, m3]

    stack = [((arb(0), S_arb), (arb(0), S_arb), (arb(0), S_arb))]
    min_lb = float("inf")
    boxes_done = 0
    while stack:
        if boxes_done >= max_boxes:
            return False, min_lb, boxes_done
        box = stack.pop()
        boxes_done += 1
        res = eval_box_P(box)
        if res == "DISJOINT":
            continue
        lbs = [float(v.lower()) for v in res]
        ubs = [float(v.upper()) for v in res]
        if min(ubs) <= 0.0:
            return False, min(ubs), boxes_done
        if min(lbs) > 0.0:
            min_lb = min(min_lb, min(lbs))
            continue
        widths = [float(hi - lo) for (lo, hi) in box]
        ax = int(np.argmax(widths))
        if widths[ax] < S_val * 1e-9:
            return False, min(lbs), boxes_done
        lo, hi = box[ax]
        mid = (lo + hi) * arb("0.5")
        b1 = list(box); b1[ax] = (lo, mid)
        b2 = list(box); b2[ax] = (mid, hi)
        stack.append(tuple(b1))
        stack.append(tuple(b2))
    return True, min_lb, boxes_done


def main():
    with open(Path(__file__).resolve().parents[2] / "search/slow3d_gas_proof/data/instances_cert.json") as f:
        data = json.load(f)

    no_w = [e for e in data if e["status"] == "NO_CONSTANT_W_IN_PRODUCT_SET"]
    lp_fail = [e for e in data if e["status"] == "LP_OK_BUT_CERT_FAIL"]
    print(f"Testing {len(no_w)} NO_CONSTANT_W_IN_PRODUCT_SET + {len(lp_fail)} LP_OK_BUT_CERT_FAIL cases")

    results = []
    t0 = time.time()
    for group_name, entries in [("NO_W_21", no_w), ("LP_FAIL_9", lp_fail)]:
        print(f"\n=== Group {group_name} ({len(entries)} instances) ===")
        l1_lp_ok = 0
        l1_arb_ok = 0
        p_lp_ok = 0
        p_arb_ok = 0
        for e in entries:
            lbl = e["label"]
            rho = [round(x, 4) for x in e["rho"]]
            ok_l1, W, m_l1 = coupled_l1_lp(e["params"])
            arb_l1_ok = False
            l1_boxes = 0
            l1_lb = None
            if ok_l1:
                l1_lp_ok += 1
                arb_l1_ok, l1_lb, l1_boxes, _ = arb_certify_coupled_l1(e["params"], W, max_boxes=6000)
                if arb_l1_ok:
                    l1_arb_ok += 1

            ok_p, P, m_p = solve_quadratic_P_lmi(e["params"])
            arb_p_ok = False
            p_boxes = 0
            p_lb = None
            if ok_p:
                p_lp_ok += 1
                arb_p_ok, p_lb, p_boxes = arb_certify_quadratic_P(e["params"], P, max_boxes=6000)
                if arb_p_ok:
                    p_arb_ok += 1

            print(
                f"  {lbl:14s} rho={str(rho):16s} | "
                f"Coupled-L1: LP={ok_l1!s:5s} (m={m_l1:+.2e}) Arb={arb_l1_ok!s:5s} ({l1_boxes}b) | "
                f"Quad-P: LMI={ok_p!s:5s} (lam={m_p:+.2e}) Arb={arb_p_ok!s:5s} ({p_boxes}b)"
            )
            results.append({
                "group": group_name, "label": lbl, "rho": e["rho"],
                "coupled_l1_lp": bool(ok_l1), "coupled_l1_margin": m_l1,
                "coupled_l1_arb": bool(arb_l1_ok), "coupled_l1_boxes": l1_boxes,
                "quad_p_lmi": bool(ok_p), "quad_p_maxlam": m_p,
                "quad_p_arb": bool(arb_p_ok), "quad_p_boxes": p_boxes,
            })
        print(f"Summary {group_name}: Coupled-L1 LP={l1_lp_ok}/{len(entries)}, Arb={l1_arb_ok}/{len(entries)} | "
              f"Quad-P LMI={p_lp_ok}/{len(entries)}, Arb={p_arb_ok}/{len(entries)}")

    with open(Path(__file__).resolve().parent / "probe2_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nElapsed: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
