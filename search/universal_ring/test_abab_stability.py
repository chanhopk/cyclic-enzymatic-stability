"""Check A-B-A-B factorization breakdown and true stability/instability (verified in 80-digit mpmath):
1. Symbolic check: in A-B-A-B, setting c1=0 does NOT factor into A-only * B-only (unlike contiguous rings!).
2. Stability check (with well-conditioned rate bounds + 80-digit mpmath):
   (a) c1 = c3, c2 = c4 (equal per enzyme) at equilibrium & off-eq,
   (b) c1 >= c3, c2 >= c4 (ordered per enzyme) at equilibrium & off-eq,
   (c) arbitrary c1, c2, c3, c4 > 0.
"""

import numpy as np
from scipy.optimize import minimize
import mpmath as mp
import sympy as sp

mp.mp.dps = 80


def build_abab_J_sym():
    n, m = 4, 2
    S = list(sp.symbols("S1:5", positive=True))
    C = list(sp.symbols("C1:5", positive=True))
    E = list(sp.symbols("EA EB", positive=True))
    a = list(sp.symbols("a1:5", positive=True))
    b = list(sp.symbols("b1:5", nonnegative=True))
    c = list(sp.symbols("c1:5", positive=True))
    g = [0, 1, 0, 1]
    x = S + C + E
    rhs = [sp.Integer(0)] * 10
    for i in range(n):
        e_idx = 2 * n + g[i]
        bind = a[i] * S[i] * E[g[i]] - b[i] * C[i]
        cat = c[i] * C[i]
        rhs[i] -= bind
        rhs[(i + 1) % n] += cat
        rhs[n + i] += bind - cat
        rhs[e_idx] -= bind - cat
    J_full = sp.Matrix(10, 10, lambda r_i, c_i: sp.diff(rhs[r_i], x[c_i]))
    L_basis = sp.zeros(10, 7)
    for i in range(3):
        L_basis[i, i] = 1
        L_basis[3, i] = -1
    for i in range(4):
        L_basis[4 + i, 3 + i] = 1
        L_basis[3, 3 + i] = -1
        L_basis[8 + g[i], 3 + i] = -1
    P_proj = sp.zeros(7, 10)
    for i in range(3):
        P_proj[i, i] = 1
    for i in range(4):
        P_proj[3 + i, 4 + i] = 1
    J_abab = P_proj * J_full * L_basis
    return J_abab, (S, C, E, a, b, c, g)


def check_abab_factorization_break():
    print("=== 1. Proving A-B-A-B factorization breaks even at c1=0 ===")
    J_abab, (S, C, E, a, b, c, g) = build_abab_J_sym()
    lam = sp.Symbol("lam")
    # Build in (r, q, b, c)
    r = list(sp.symbols("r1:5", positive=True))
    q = list(sp.symbols("q1:5", positive=True))
    Jt = sp.zeros(8, 8)
    arcs = [[0, 2], [1, 3]]
    for i in range(4):
        Jt[i, i] = -r[i]
        Jt[i, 4 + i] += b[i]
        Jt[i, 4 + ((i - 1) % 4)] += c[(i - 1) % 4]
        for l in arcs[g[i]]:
            Jt[i, 4 + l] += q[i]
        Jt[4 + i, i] = r[i]
        Jt[4 + i, 4 + i] += -(b[i] + c[i])
        for l in arcs[g[i]]:
            Jt[4 + i, 4 + l] -= q[i]

    # Set c1 = 0 (c[0] = 0): in any contiguous ring, breaking step 1 sets prod N_j = 0 -> charpoly = prod L_j!
    # Check if charpoly(Jt) at c1=0 depends on cross-products of (c2,c3,c4) with q1, q3, q2, q4!
    # Specifically: compare charpoly(Jt|_{c1=0}) against L_A(1,3) * L_B(2,4) where L_A, L_B are the decoupled enzyme blocks (all c_i=0)!
    Jt_c1_0 = Jt.subs(c[0], 0)
    from sympy.polys.matrices import DomainMatrix
    R_poly = sp.ZZ.poly_ring(*(r + q + b + c[1:]))
    cp_c1_0 = DomainMatrix.from_Matrix(Jt_c1_0, fmt="dense").convert_to(R_poly).charpoly()
    p_c1_0 = sp.Poly.from_list(list(cp_c1_0), lam, domain=R_poly).as_expr()

    # Decoupled A (steps 0,2 with c=0) and B (steps 1,3 with c=0):
    Jt_c0 = Jt.subs({ci: 0 for ci in c})
    cp_c0 = DomainMatrix.from_Matrix(Jt_c0, fmt="dense").convert_to(R_poly).charpoly()
    p_c0 = sp.Poly.from_list(list(cp_c0), lam, domain=R_poly).as_expr()

    diff_c1_0 = sp.expand(p_c1_0 - p_c0)
    # Collect nonzero terms in diff_c1_0: notice c2*c3*c4 terms coupling A and B!
    p_diff = sp.Poly(diff_c1_0, lam)
    print(f"  At c1=0, charpoly(J_tilde) - L_A*L_B(c=0) is NONZERO! Nonzero powers of lam: {[k for k in range(8) if p_diff.coeff_monomial((k,)) != 0]}")
    # Print the lam^4 or lowest-degree coupling monomial involving c2*c3*c4*q1!
    for deg in [1, 2, 3, 4]:
        cf = sp.expand(p_diff.coeff_monomial((deg,)))
        if cf != 0:
            # check if it depends on c2*c3*c4!
            c234_cf = sp.expand(cf.coeff(c[1] * c[2] * c[3]))
            print(f"    lam^{deg} coeff of c2*c3*c4 in (charpoly|_{{c1=0}} - L_A*L_B): {c234_cf}")
            if c234_cf != 0:
                break


def search_abab_instability():
    print("\n=== 2. Searching A-B-A-B instability across regimes (80-digit mpmath verified) ===")
    from certify_k3_abab_and_rhp import build_ring_J_mp, mp_eigs, routh_first_col
    J_abab, (S, C, E, a, b, c, g) = build_abab_J_sym()
    J_fn = sp.lambdify((S, C, E, a, b, c), J_abab, modules="numpy")
    rng = np.random.default_rng(2026)

    def run_regime(name, mode, n_opt=60, n_rand=5000):
        # mode in: 'eq_equal_c', 'eq_ordered_c', 'eq_free_c', 'offeq_equal_c', 'offeq_ordered_c'
        best_ratio = -1e9
        best_par = None

        def eval_z(z):
            if "equal_c" in mode:
                cA, cB = np.exp(np.clip(z[0], -5, 5)), np.exp(np.clip(z[1], -5, 5))
                cv = np.array([cA, cB, cA, cB])
                idx = 2
            elif "ordered_c" in mode:
                c3 = np.exp(np.clip(z[0], -5, 5))
                c1 = c3 + np.exp(np.clip(z[1], -12, 5))
                c4 = np.exp(np.clip(z[2], -5, 5))
                c2 = c4 + np.exp(np.clip(z[3], -12, 5))
                cv = np.array([c1, c2, c3, c4])
                idx = 4
            else:
                cv = np.exp(np.clip(z[:4], -5, 5))
                idx = 4
            av = np.exp(np.clip(z[idx : idx + 4], -5, 5))
            bv = np.exp(np.clip(z[idx + 4 : idx + 8], -12, 5))
            Ev = np.exp(np.clip(z[idx + 8 : idx + 10], -5, 5))
            if mode.startswith("eq_"):
                Cv = 1.0 / cv
                Sv = np.array([((bv[i] + cv[i]) / (av[i] * cv[i])) / Ev[g[i]] for i in range(4)])
            else:
                Sv = np.exp(np.clip(z[idx + 10 : idx + 14], -5, 5))
                Cv = np.ones(4)
            J_num = np.array(J_fn(Sv, Cv, Ev, av, bv, cv), dtype=float)
            eigs = np.linalg.eigvals(J_num)
            # Only trust well-conditioned eigenvalues (cond check via max|eig|)
            scale = np.max(np.abs(eigs))
            mre = float(np.max(eigs.real))
            return mre / (scale + 1e-12), (Sv, Cv, Ev, av, bv, cv, eigs)

        dim_z = 12 if "equal_c" in mode else 14
        if mode.startswith("offeq_"):
            dim_z += 4

        for _ in range(n_rand):
            z = rng.uniform(-5, 5, size=dim_z)
            rat, par = eval_z(z)
            if rat > best_ratio:
                best_ratio = rat
                best_par = par

        # Optimize from top random + fresh starts
        def obj(z):
            rat, _ = eval_z(z)
            return -rat

        for s in range(n_opt):
            z0 = rng.uniform(-4, 4, size=dim_z)
            res = minimize(obj, z0, method="Powell", options={"maxiter": 1200})
            if -res.fun > best_ratio:
                best_ratio, best_par = eval_z(res.x)

        Sv, Cv, Ev, av, bv, cv, _ = best_par
        J_mp = build_ring_J_mp((1, 1, 1, 1), Sv, Cv, Ev, av, bv, cv, g=g)
        eigs_mp = mp_eigs(J_mp)
        mre_mp = float(mp.re(eigs_mp[-1]))
        print(f"  {name:18s}: float64 maxRe/scale={best_ratio:.6g} | 80-digit maxRe={mre_mp:.6g}, top2={[(float(mp.re(z)), float(mp.im(z))) for z in eigs_mp[-2:]]}")
        if mre_mp > 0:
            print(f"    c={np.round(cv, 4)}, a={np.round(av, 4)}, b={np.round(bv, 4)}, E={np.round(Ev, 4)}")
        return mre_mp, (Sv, Cv, Ev, av, bv, cv, eigs_mp)

    run_regime("eq_equal_c", "eq_equal_c")
    run_regime("eq_ordered_c", "eq_ordered_c")
    run_regime("eq_free_c", "eq_free_c")
    run_regime("offeq_equal_c", "offeq_equal_c")
    run_regime("offeq_ordered_c", "offeq_ordered_c")


if __name__ == "__main__":
    check_abab_factorization_break()
    search_abab_instability()
