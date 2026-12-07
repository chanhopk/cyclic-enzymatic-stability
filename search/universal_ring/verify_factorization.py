"""Exact SymPy verification of Deliverable 1:
1. Closed-form arc polynomials L_k(lam; x) and N_k(lam; x) for k = 1, 2, 3, 4.
2. Universal off-equilibrium factorization:
     lam * det(lam * I_{2n-1} - J_red(x)) == prod_j L_j(lam; x) - prod_j N_j(lam; x)
   for rings: (1), (2), (1,1), (2,1), (2,2), (2,1,1), (2,2,1), (2,2,2), (3,1), (3,2).
3. Exact lambda=0 and lambda^1 identities:
     L_j(0) == N_j(0) == prod_{i in I_j} (c_i * r_i),
     L_j'(0) - N_j'(0) == (prod c_i r_i) * sum_{l in I_j} (1/c_l)*(1 + (b_l+c_l)/r_l + sum_s q_s/r_s).
4. Contrast check: non-contiguous interleaved sharing A-B-A-B.
"""

import json
import time
from pathlib import Path
import sympy as sp


def build_arc_matrix(k, r, q, b, c):
    """Build the 2k x 2k arc matrix A_j in coordinates (dS_1, dC_1, ..., dS_k, dC_k)."""
    A = sp.zeros(2 * k, 2 * k)
    for i in range(k):
        rowS = 2 * i
        rowC = 2 * i + 1
        # dS_i_dot = -r_i dS_i + b_i dC_i + q_i sum_l dC_l + c_{i-1} dC_{i-1} (if i > 0)
        A[rowS, 2 * i] = -r[i]
        A[rowS, 2 * i + 1] += b[i]
        for l in range(k):
            A[rowS, 2 * l + 1] += q[i]
        if i > 0:
            A[rowS, 2 * (i - 1) + 1] += c[i - 1]
        # dC_i_dot = r_i dS_i - (b_i + c_i) dC_i - q_i sum_l dC_l
        A[rowC, 2 * i] = r[i]
        A[rowC, 2 * i + 1] += -(b[i] + c[i])
        for l in range(k):
            A[rowC, 2 * l + 1] -= q[i]
    return A


def closed_form_LN(k, r, q, b, c, lam):
    """Compute closed-form L_k(lam) and N_k(lam) from our general theorem."""
    d = [lam**2 + (b[i] + c[i] + r[i]) * lam + c[i] * r[i] for i in range(k)]

    def prod_d(lo, hi):
        out = sp.Integer(1)
        for s in range(lo, hi + 1):
            out *= d[s]
        return out

    def prod_cr(lo, hi):
        # prod_{s=lo}^{hi} c_{s-1} * r_s (0-based: s in lo..hi means c[s-1]*r[s])
        out = sp.Integer(1)
        for s in range(lo, hi + 1):
            out *= c[s - 1] * r[s]
        return out

    L = prod_d(0, k - 1)
    extra = sp.Integer(0)
    for j in range(k):
        for m in range(j, k):
            extra += q[j] * prod_cr(j + 1, m) * prod_d(0, j - 1) * prod_d(m + 1, k - 1)
    L = sp.expand(L + lam * extra)

    R = [sp.Integer(0)] * k
    R[0] = r[0]
    for m in range(1, k):
        R[m] = R[m - 1] * c[m - 1] * r[m]

    N_sum = sp.Integer(0)
    for m in range(k):
        for j in range(m + 1, k):
            N_sum += q[j] * R[m] * prod_cr(j + 1, k - 1) * prod_d(m + 1, j - 1)
    N = sp.expand(c[k - 1] * R[k - 1] - lam * c[k - 1] * N_sum)
    return L, N


def verify_arc_closed_forms():
    print("=== 1. Verifying closed-form L_k, N_k against matrix det & adjugate ===")
    lam = sp.Symbol("lam")
    results = {}
    for k in [1, 2, 3, 4]:
        t0 = time.time()
        r = sp.symbols(f"r0:{k}", positive=True)
        q = sp.symbols(f"q0:{k}", positive=True)
        b = sp.symbols(f"b0:{k}", nonnegative=True)
        c = sp.symbols(f"c0:{k}", positive=True)
        A = build_arc_matrix(k, r, q, b, c)
        M = lam * sp.eye(2 * k) - A
        L_mat = sp.expand(M.det(method="berkowitz"))
        # N_mat = c_{k-1} * (-1)^(1 + 2k) * det(M with row 0 and col 2k-1 deleted)
        minor = M.minor_submatrix(0, 2 * k - 1)
        N_mat = sp.expand(-c[k - 1] * minor.det(method="berkowitz"))

        L_cf, N_cf = closed_form_LN(k, r, q, b, c, lam)
        assert sp.expand(L_mat - L_cf) == 0, f"L mismatch at k={k}"
        assert sp.expand(N_mat - N_cf) == 0, f"N mismatch at k={k}"

        deg_L = sp.Poly(L_cf, lam).degree()
        deg_N = sp.Poly(N_cf, lam).degree()

        # Check lambda=0 and lambda^1 identities
        L0 = sp.expand(L_cf.subs(lam, 0))
        N0 = sp.expand(N_cf.subs(lam, 0))
        prod_cr = sp.prod(c[i] * r[i] for i in range(k))
        assert sp.expand(L0 - prod_cr) == 0
        assert sp.expand(N0 - prod_cr) == 0

        dL_dN = sp.expand(sp.diff(L_cf - N_cf, lam).subs(lam, 0))
        sum_q_r = sum(q[s] / r[s] for s in range(k))
        cf_lin = sp.expand(
            prod_cr * sum((1 + (b[l] + c[l]) / r[l] + sum_q_r) / c[l] for l in range(k))
        )
        assert sp.expand(dL_dN - cf_lin) == 0

        dt = time.time() - t0
        print(
            f"  k={k}: L_mat==L_cf, N_mat==N_cf, deg(L)={deg_L}, deg(N)={deg_N}, "
            f"L(0)==N(0)==prod(c_i r_i), L'(0)-N'(0) exact ({dt:.2f}s)"
        )
        results[f"k={k}"] = {"deg_L": deg_L, "deg_N": deg_N, "elapsed_s": round(dt, 3)}
    return results


def build_ring_jacobian_red(arc_lengths):
    """Build full mass-action ODE and reduced (2n-1)x(2n-1) stoichiometric Jacobian J_red(x)
    for arbitrary partition (k_1, ..., k_m), using an independent elimination (eliminate S_n and all E_j)."""
    m = len(arc_lengths)
    n = sum(arc_lengths)
    S = list(sp.symbols(f"S1:{n+1}", positive=True))
    C = list(sp.symbols(f"C1:{n+1}", positive=True))
    E = list(sp.symbols(f"E1:{m+1}", positive=True))
    a = list(sp.symbols(f"a1:{n+1}", positive=True))
    b = list(sp.symbols(f"b1:{n+1}", nonnegative=True))
    c = list(sp.symbols(f"c1:{n+1}", positive=True))

    g = []
    for j, kj in enumerate(arc_lengths):
        g.extend([j] * kj)

    x = S + C + E
    rhs = [sp.Integer(0)] * (2 * n + m)
    for i in range(n):
        e_idx = 2 * n + g[i]
        bind = a[i] * S[i] * E[g[i]] - b[i] * C[i]
        cat = c[i] * C[i]
        rhs[i] -= bind
        rhs[(i + 1) % n] += cat
        rhs[n + i] += bind - cat
        rhs[e_idx] -= bind - cat

    J_full = sp.Matrix(2 * n + m, 2 * n + m, lambda r_i, c_i: sp.diff(rhs[r_i], x[c_i]))

    # Independent check: conservation matrix C_cons * J_full == 0
    C_cons = sp.zeros(m + 1, 2 * n + m)
    for i in range(2 * n):
        C_cons[0, i] = 1
    for i in range(n):
        C_cons[1 + g[i], n + i] = 1
    for j in range(m):
        C_cons[1 + j, 2 * n + j] = 1
    assert (C_cons * J_full).is_zero_matrix

    # Basis L_basis for ker(C_cons) of size (2n+m) x (2n-1):
    # coordinates y = (S_1..S_{n-1}, C_1..C_n) -> S_n = -(sum S_1..n-1 + sum C_1..n), E_j = -sum_{i in I_j} C_i
    dim = 2 * n - 1
    L_basis = sp.zeros(2 * n + m, dim)
    for i in range(n - 1):
        L_basis[i, i] = 1
        L_basis[n - 1, i] = -1
    for i in range(n):
        L_basis[n + i, n - 1 + i] = 1
        L_basis[n - 1, n - 1 + i] = -1
        L_basis[2 * n + g[i], n - 1 + i] = -1

    P_proj = sp.zeros(dim, 2 * n + m)
    for i in range(n - 1):
        P_proj[i, i] = 1
    for i in range(n):
        P_proj[n - 1 + i, n + i] = 1

    assert (C_cons * L_basis).is_zero_matrix
    assert P_proj * L_basis == sp.eye(dim)
    J_red = P_proj * J_full * L_basis
    return J_red, (S, C, E, a, b, c, g)


def verify_ring_factorization(arc_lengths):
    t0 = time.time()
    n = sum(arc_lengths)
    m = len(arc_lengths)
    J_red, (S, C, E, a, b, c, g) = build_ring_jacobian_red(arc_lengths)
    lam = sp.Symbol("lam")

    # Re-express J_red in r_i = a_i * E_{g(i)}, q_i = a_i * S_i and verify exact entrywise match
    r_sym = list(sp.symbols(f"r1:{n+1}", positive=True))
    q_sym = list(sp.symbols(f"q1:{n+1}", positive=True))
    subs_back = {}
    for i in range(n):
        subs_back[r_sym[i]] = a[i] * E[g[i]]
        subs_back[q_sym[i]] = a[i] * S[i]

    # Build J_red directly in (r, q, b, c) via substitution of S_i -> q_i/a_i, E_j -> r_{first(j)}/a_{first(j)}?
    # Better: substitute a_i*E_{g(i)} -> r_i and a_i*S_i -> q_i cleanly using a_i = 1, E_j = ..., Wait:
    # Each entry of J_red is linear in {a_i*E_{g(i)}, a_i*S_i, b_i, c_i}, so define J_rq from exact pattern and verify J_rq.subs(subs_back) == J_red!
    # Wait: in build_ring_jacobian_red, a_i ONLY appears multiplied by E_{g(i)} or S_i!
    # So replacing S_i -> q_i/a_i, E_j -> r_sym[first(j)]/a[first(j)]? Careful: E_j multiplies a_i for ALL i in arc j!
    # Instead, let's build J_rq cleanly from r_sym, q_sym, b, c and assert (J_rq.subs(subs_back) - J_red).is_zero_matrix!
    # Actually, let's build the 2n x 2n matrix J_tilde_rq in (r,q,b,c) and restrict to ker(sum dS_i + dC_i = 0):
    J_tilde_rq = sp.zeros(2 * n, 2 * n)
    # Coordinates (S_1..S_n, C_1..C_n)
    for j_idx, kj in enumerate(arc_lengths):
        start = sum(arc_lengths[:j_idx])
        I_j = range(start, start + kj)
        for i in I_j:
            J_tilde_rq[i, i] = -r_sym[i]
            J_tilde_rq[i, n + i] += b[i]
            J_tilde_rq[i, n + ((i - 1) % n)] += c[(i - 1) % n]
            for l in I_j:
                J_tilde_rq[i, n + l] += q_sym[i]
            J_tilde_rq[n + i, i] = r_sym[i]
            J_tilde_rq[n + i, n + i] += -(b[i] + c[i])
            for l in I_j:
                J_tilde_rq[n + i, n + l] -= q_sym[i]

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
    J_rq = P_sub * J_tilde_rq * L_sub
    assert sp.simplify(J_rq.subs(subs_back) - J_red).is_zero_matrix

    # Compute charpoly of J_rq using DomainMatrix over ZZ[r,q,b,c]!
    from sympy.polys.matrices import DomainMatrix
    R_poly = sp.ZZ.poly_ring(*(r_sym + q_sym + b + c))
    dm = DomainMatrix.from_Matrix(J_rq, fmt="dense").convert_to(R_poly)
    cp_coeffs = dm.charpoly()  # monic coeffs [1, a_1, ..., a_{2n-1}] for det(lam*I - J_rq)
    # Build lam * det(lam*I - J_rq)
    lam_p = sp.Poly.from_list([R_poly.one] + list(cp_coeffs[1:]) + [R_poly.zero], lam, domain=R_poly)

    # Build prod L_j - prod N_j in R_poly[lam]
    L_prod_p = sp.Poly(1, lam, domain=R_poly)
    N_prod_p = sp.Poly(1, lam, domain=R_poly)
    offset = 0
    for j, kj in enumerate(arc_lengths):
        Lj, Nj = closed_form_LN(
            kj,
            r_sym[offset : offset + kj],
            q_sym[offset : offset + kj],
            b[offset : offset + kj],
            c[offset : offset + kj],
            lam,
        )
        L_prod_p = L_prod_p * sp.Poly(Lj, lam, domain=R_poly)
        N_prod_p = N_prod_p * sp.Poly(Nj, lam, domain=R_poly)
        offset += kj

    rhs_p = L_prod_p - N_prod_p
    assert lam_p == rhs_p, f"Factorization failed for {arc_lengths}!"

    # Check a_{2n-1} > 0: all monomials of cp_coeffs[-1] (in r,q,b,c) are strictly positive,
    # and match closed-form sum formula!
    a_const_elem = cp_coeffs[-1]
    a_const_poly = a_const_elem.as_expr()
    pa_rq = sp.Poly(a_const_poly, *(r_sym + q_sym + b + c))
    assert all(cf > 0 for cf in pa_rq.coeffs())

    # Also check exact match with our closed-form a_{2n-1} formula
    prod_all = sp.prod(c[i] * r_sym[i] for i in range(n))
    sum_arcs = sp.Integer(0)
    offset = 0
    for kj in arc_lengths:
        I_j = range(offset, offset + kj)
        sum_qr = sum(q_sym[s] / r_sym[s] for s in I_j)
        sum_arcs += sum((1 + (b[l] + c[l]) / r_sym[l] + sum_qr) / c[l] for l in I_j)
        offset += kj
    a_cf = sp.expand(prod_all * sum_arcs)
    assert sp.expand(a_const_poly - a_cf) == 0

    dt = time.time() - t0
    print(
        f"  ring {arc_lengths} (dim={dim}): identity==0, a_{dim} has {len(pa_rq.terms())} positive monomials in (r,q,b,c) ({dt:.2f}s)"
    )
    return {
        "partition": list(arc_lengths),
        "dim": dim,
        "identity_zero": True,
        "a_const_monomials_rq": len(pa_rq.terms()),
        "elapsed_s": round(dt, 3),
    }


def check_abab_contrast():
    print("\n=== 3. Contrast Check: Non-Contiguous Interleaved Sharing A-B-A-B ===")
    t0 = time.time()
    # 4-state ring: step 0 (S1->S2): enzyme A (E0); step 1 (S2->S3): enzyme B (E1);
    # step 2 (S3->S4): enzyme A (E0); step 3 (S4->S1): enzyme B (E1).
    n, m = 4, 2
    S = list(sp.symbols("S1:5", positive=True))
    C = list(sp.symbols("C1:5", positive=True))
    E = list(sp.symbols("EA EB", positive=True))
    a = list(sp.symbols("a1:5", positive=True))
    b = list(sp.symbols("b1:5", nonnegative=True))
    c = list(sp.symbols("c1:5", positive=True))
    g = [0, 1, 0, 1]  # A-B-A-B

    x = S + C + E
    rhs = [sp.Integer(0)] * (2 * n + m)
    for i in range(n):
        e_idx = 2 * n + g[i]
        bind = a[i] * S[i] * E[g[i]] - b[i] * C[i]
        cat = c[i] * C[i]
        rhs[i] -= bind
        rhs[(i + 1) % n] += cat
        rhs[n + i] += bind - cat
        rhs[e_idx] -= bind - cat

    J_full = sp.Matrix(2 * n + m, 2 * n + m, lambda r_i, c_i: sp.diff(rhs[r_i], x[c_i]))
    dim = 2 * n - 1
    L_basis = sp.zeros(2 * n + m, dim)
    for i in range(n - 1):
        L_basis[i, i] = 1
        L_basis[n - 1, i] = -1
    for i in range(n):
        L_basis[n + i, n - 1 + i] = 1
        L_basis[n - 1, n - 1 + i] = -1
        L_basis[2 * n + g[i], n - 1 + i] = -1
    P_proj = sp.zeros(dim, 2 * n + m)
    for i in range(n - 1):
        P_proj[i, i] = 1
    for i in range(n):
        P_proj[n - 1 + i, n + i] = 1
    J_red = P_proj * J_full * L_basis

    lam = sp.Symbol("lam")
    char_abab = sp.expand(lam * (lam * sp.eye(dim) - J_red).det(method="berkowitz"))

    # Test if char_abab can be factored as L_A * L_B - N_A * N_B where A depends ONLY on (1,3) and B ONLY on (2,4),
    # or check cross-terms between q1, q3 and q2, q4 and check stability!
    # Also check symmetric case c1=c3, c2=c4 (and c1>=c3, c2>=c4)!
    # Notice: let's inspect the coefficients of char_abab when c1=c3=1, c2=c4=1, b=0, and see if Hurwitz can fail!
    # Even simpler: evaluate J_red numerically or rationally for equal catalytic rates c1=c3, c2=c4!
    # Wait: let's check both (1) whether A-B-A-B can have a positive real root or Hopf instability even with c1=c3, c2=c4,
    # and (2) whether char_abab fails to split into independent enzyme blocks!
    # In A-B-A-B, at equilibrium, C_i = v/c_i, S_i = ((b_i+c_i)/(a_i c_i)) * v / E_{g(i)}.
    # Wait: let's search for instability in A-B-A-B with c1=c3=1, c2=c4=1 (and also c1>=c3, c2>=c4)!
    import numpy as np

    rng = np.random.default_rng(20261205)
    # Build fast numerical evaluator for J_red in A-B-A-B
    J_func = sp.lambdify((S, C, E, a, b, c), J_red, modules="numpy")

    def sample_instability(equal_c=True, ordered_c=True, n_trials=2000):
        best_max_re = -1e9
        best_witness = None
        for _ in range(n_trials):
            if equal_c:
                cA = 10 ** rng.uniform(-3, 3)
                cB = 10 ** rng.uniform(-3, 3)
                c_val = [cA, cB, cA, cB]
            elif ordered_c:
                c3 = 10 ** rng.uniform(-3, 3)
                c1 = c3 * 10 ** rng.uniform(0, 3)
                c4 = 10 ** rng.uniform(-3, 3)
                c2 = c4 * 10 ** rng.uniform(0, 3)
                c_val = [c1, c2, c3, c4]
            else:
                c_val = [10 ** rng.uniform(-3, 3) for _ in range(4)]

            a_val = [10 ** rng.uniform(-4, 4) for _ in range(4)]
            b_val = [0.0 if rng.random() < 0.3 else 10 ** rng.uniform(-4, 4) for _ in range(4)]
            # Equilibrium parameterization: v = 1, E_A, E_B > 0
            E_val = [10 ** rng.uniform(-4, 2), 10 ** rng.uniform(-4, 2)]
            C_val = [1.0 / cv for cv in c_val]
            S_val = [((b_val[i] + c_val[i]) / (a_val[i] * c_val[i])) / E_val[g[i]] for i in range(4)]
            J_num = np.array(J_func(S_val, C_val, E_val, a_val, b_val, c_val), dtype=float)
            eigs = np.linalg.eigvals(J_num)
            max_re = float(np.max(eigs.real))
            if max_re > best_max_re:
                best_max_re = max_re
                best_witness = dict(S=S_val, C=C_val, E=E_val, a=a_val, b=b_val, c=c_val, eigs=[(float(z.real), float(z.imag)) for z in eigs])
        return best_max_re, best_witness

    max_eq, wit_eq = sample_instability(equal_c=True, ordered_c=False, n_trials=3000)
    print(f"  A-B-A-B equal c (c1=c3, c2=c4) equilibrium max Re(lam) in 3000 draws: {max_eq:.6g}")

    # Also test OFF-EQUILIBRIUM A-B-A-B with c1=c3=1, c2=c4=1!
    best_off = -1e9
    wit_off = None
    for _ in range(3000):
        cA = 10 ** rng.uniform(-3, 3)
        cB = 10 ** rng.uniform(-3, 3)
        c_val = [cA, cB, cA, cB]
        a_val = [10 ** rng.uniform(-4, 4) for _ in range(4)]
        b_val = [0.0 if rng.random() < 0.3 else 10 ** rng.uniform(-4, 4) for _ in range(4)]
        E_val = [10 ** rng.uniform(-4, 4) for _ in range(2)]
        S_val = [10 ** rng.uniform(-4, 4) for _ in range(4)]
        C_val = [1.0] * 4
        J_num = np.array(J_func(S_val, C_val, E_val, a_val, b_val, c_val), dtype=float)
        eigs = np.linalg.eigvals(J_num)
        max_re = float(np.max(eigs.real))
        if max_re > best_off:
            best_off = max_re
            wit_off = dict(S=S_val, E=E_val, a=a_val, b=b_val, c=c_val, eigs=[(float(z.real), float(z.imag)) for z in eigs])
    print(f"  A-B-A-B equal c (c1=c3, c2=c4) OFF-EQ max Re(lam) in 3000 draws: {best_off:.6g}")

    # Check if a_{7}(x) = det(-J_red) can be NEGATIVE in A-B-A-B!
    a7_abab = sp.expand((-J_red).det(method="berkowitz"))
    vars_abab = S + E + a + b + c
    pa7 = sp.Poly(a7_abab, *vars_abab)
    neg_terms = [(m, cf) for m, cf in pa7.terms() if cf < 0]
    pos_terms = [(m, cf) for m, cf in pa7.terms() if cf > 0]
    print(f"  A-B-A-B det(-J_red): {len(pos_terms)} positive monomials, {len(neg_terms)} negative monomials!")

    dt = time.time() - t0
    return {
        "max_re_eq_equal_c": max_eq,
        "max_re_offeq_equal_c": best_off,
        "det_neg_J_pos_terms": len(pos_terms),
        "det_neg_J_neg_terms": len(neg_terms),
        "wit_eq_sample": wit_eq if max_eq > 0 else None,
        "wit_off_sample": wit_off if best_off > 0 else None,
        "elapsed_s": round(dt, 3),
    }


def main():
    t_all = time.time()
    out = {}
    out["arc_closed_forms"] = verify_arc_closed_forms()

    print("\n=== 2. Verifying universal factorization on concrete rings ===")
    ring_results = []
    for part in [(1,), (2,), (1, 1), (2, 1), (2, 2), (2, 1, 1), (2, 2, 1), (2, 2, 2), (3, 1), (3, 2)]:
        ring_results.append(verify_ring_factorization(part))
    out["rings"] = ring_results
    out["abab"] = check_abab_contrast()
    out["total_elapsed_s"] = round(time.time() - t_all, 3)

    out_path = Path(__file__).parent / "data" / "factorization_verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} in {out['total_elapsed_s']}s")


if __name__ == "__main__":
    main()
