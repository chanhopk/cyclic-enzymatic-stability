"""T2 Exact SymPy Certification for Deliverable 2:
1. 1-step arc (k=1): L_1 Hurwitz and |L_1(iw)|^2 - |N_1(iw)|^2 > w^4 > 0 unconditionally
   (for all r1, q1, c1 > 0, b1 >= 0, w > 0), plus face b1=0 survival.
2. 2-step arc (k=2, c1 = c2 + dc, dc >= 0): L_2 Hurwitz (a1..a4, H2, H3 > 0) and
   |L_2(iw)|^2 - |N_2(iw)|^2 > w^8 > 0 via completing-the-square (C2, C0, 4*C2*C0 - C1_neg^2 > 0),
   plus worst-face (b1=b2=dc=0) survival.
3. Exact fast-unbinding slow-limit transfer factorization for arbitrary (k_1,...,k_m),
   verified symbolically on (2,1), (2,2), (2,1,1), (2,2,2), (3,1).
4. Numerical diagnostics for the conjectured limiting single-arm threshold
   rho_crit(m) = cos^{2m-1}(pi/(2m-1)), plus exact rational Routh instability
   witnesses for the frozen slow (2,2,2) system at
   (rho1, rho2, rho3) = (32/100, 1000, 1000) and (1/2, 2, 2).
"""

import json
import time
from pathlib import Path
import numpy as np
import mpmath as mp
import sympy as sp
from sympy.polys.matrices import DomainMatrix
from verify_factorization import closed_form_LN

mp.mp.dps = 80


def certify_k1_and_k2():
    print("=== 1. Certifying k=1 and k=2 single-arc Hurwitz + strict modulus dominance (T2) ===")
    lam = sp.Symbol("lam")
    ws = sp.Symbol("ws", positive=True)
    W = sp.Symbol("W", positive=True)

    # --- k = 1 ---
    r1, q1, b1, c1 = sp.symbols("r1 q1 b1 c1", positive=True)
    L1, N1 = closed_form_LN(1, [r1], [q1], [b1], [c1], lam)
    pL1 = sp.Poly(L1, lam)
    coeffs1 = pL1.all_coeffs()[1:]
    for nm, cf in zip(["a1", "a2"], coeffs1):
        p = sp.Poly(cf, r1, q1, b1, c1)
        assert all(v > 0 for v in p.coeffs()), f"k=1 {nm} negative!"
        assert sp.Poly(cf.subs(b1, 0), r1, q1, c1).coeffs()  # non-empty at b1=0
    diff1 = sp.expand((L1.subs(lam, sp.I * ws) * L1.subs(lam, -sp.I * ws) - N1 * N1) / ws**2)
    p_diff1 = sp.Poly(diff1, ws, r1, q1, b1, c1)
    assert all(v > 0 for v in p_diff1.coeffs())
    p_diff1_face = sp.Poly(diff1.subs(b1, 0), ws, r1, q1, c1)
    assert all(v > 0 for v in p_diff1_face.coeffs())
    print(f"  k=1: a1, a2 > 0; (|L1(iw)|^2 - |N1(iw)|^2)/w^2 has {len(p_diff1.terms())} positive monomials "
          f"({len(p_diff1_face.terms())} at b1=0), 0 negative!")

    # --- k = 2 with c1 = c2 + dc ---
    r1s, r2s, q1s, q2s, b1s, b2s, c2s, dcs = sp.symbols("r1s r2s q1s q2s b1s b2s c2s dcs", positive=True)
    c1s = c2s + dcs
    L2, N2 = closed_form_LN(2, [r1s, r2s], [q1s, q2s], [b1s, b2s], [c1s, c2s], lam)
    pL2 = sp.Poly(L2, lam)
    a1, a2, a3, a4 = pL2.all_coeffs()[1:]
    H2 = sp.expand(a1 * a2 - a3)
    H3 = sp.expand(a3 * H2 - a1**2 * a4)

    vars2 = (r1s, r2s, q1s, q2s, b1s, b2s, c2s, dcs)
    hurwitz_counts = {}
    hurwitz_face_counts = {}
    for nm, ex in [("a1", a1), ("a2", a2), ("a3", a3), ("a4", a4), ("H2", H2), ("H3", H3)]:
        p = sp.Poly(ex, *vars2)
        assert all(v > 0 for v in p.coeffs()), f"k=2 {nm} negative!"
        pf = sp.Poly(ex.subs({b1s: 0, b2s: 0, dcs: 0}), r1s, r2s, q1s, q2s, c2s)
        assert len(pf.terms()) > 0 and all(v > 0 for v in pf.coeffs())
        hurwitz_counts[nm] = len(p.terms())
        hurwitz_face_counts[nm] = len(pf.terms())

    diff2_w2 = sp.expand((L2.subs(lam, sp.I * ws) * L2.subs(lam, -sp.I * ws)
                          - N2.subs(lam, sp.I * ws) * N2.subs(lam, -sp.I * ws)) / ws**2)
    C3, C2, C1, C0 = sp.Poly(diff2_w2.subs(ws**2, W), W).all_coeffs()
    assert C3 == 1
    pC2 = sp.Poly(C2, *vars2)
    pC0 = sp.Poly(C0, *vars2)
    assert all(v > 0 for v in pC2.coeffs())
    assert all(v > 0 for v in pC0.coeffs())
    pC1 = sp.Poly(C1, *vars2)
    C1_neg = sum((-cf) * sp.Mul(*[v**e for v, e in zip(vars2, mon)]) for mon, cf in pC1.terms() if cf < 0)
    rem = sp.expand(4 * C2 * C0 - C1_neg**2)
    p_rem = sp.Poly(rem, *vars2)
    assert all(v > 0 for v in p_rem.coeffs())
    p_rem_face = sp.Poly(rem.subs({b1s: 0, b2s: 0, dcs: 0}), r1s, r2s, q1s, q2s, c2s)
    assert len(p_rem_face.terms()) > 0 and all(v > 0 for v in p_rem_face.coeffs())

    print(f"  k=2: Hurwitz counts={hurwitz_counts}, face={hurwitz_face_counts}")
    print(f"       C2={len(pC2.terms())} pos, C0={len(pC0.terms())} pos, 4*C2*C0 - C1_neg^2={len(p_rem.terms())} pos "
          f"(face {len(p_rem_face.terms())} pos), 0 negative!")
    return {
        "k1_diff_terms": len(p_diff1.terms()),
        "k1_face_terms": len(p_diff1_face.terms()),
        "k2_hurwitz_terms": hurwitz_counts,
        "k2_hurwitz_face_terms": hurwitz_face_counts,
        "k2_C2_terms": len(pC2.terms()),
        "k2_C0_terms": len(pC0.terms()),
        "k2_rem_terms": len(p_rem.terms()),
        "k2_rem_face_terms": len(p_rem_face.terms()),
    }


def closed_form_slow_LN(k, p, t, c, lam):
    """Exact slow-limit arc polynomials tilde_L_k(lam), tilde_N_k(lam)."""
    d = [lam + c[i] * p[i] for i in range(k)]

    def prod_d(lo, hi):
        out = sp.Integer(1)
        for s in range(lo, hi + 1):
            out *= d[s]
        return out

    def prod_cp(lo, hi):
        out = sp.Integer(1)
        for s in range(lo, hi + 1):
            out *= c[s - 1] * p[s]
        return out

    L = prod_d(0, k - 1)
    extra = sp.Integer(0)
    for j in range(k):
        for m in range(j, k):
            extra += t[j] * prod_cp(j + 1, m) * prod_d(0, j - 1) * prod_d(m + 1, k - 1)
    L = sp.expand(L + lam * extra)

    P = [sp.Integer(0)] * k
    P[0] = p[0]
    for m in range(1, k):
        P[m] = P[m - 1] * c[m - 1] * p[m]

    N_sum = sp.Integer(0)
    for m in range(k):
        for j in range(m + 1, k):
            N_sum += t[j] * P[m] * prod_cp(j + 1, k - 1) * prod_d(m + 1, j - 1)
    N = sp.expand(c[k - 1] * P[k - 1] - lam * c[k - 1] * N_sum)
    return L, N


def verify_slow_factorization():
    print("\n=== 2. Verifying exact fast-unbinding slow-limit transfer factorization (T2) ===")
    lam = sp.Symbol("lam")
    results = []
    for part in [(2, 1), (2, 2), (2, 1, 1), (2, 2, 2), (3, 1)]:
        t0 = time.time()
        n = sum(part)
        m = len(part)
        p = list(sp.symbols(f"p1:{n+1}", positive=True))
        t = list(sp.symbols(f"t1:{n+1}", positive=True))
        c = list(sp.symbols(f"c1:{n+1}", positive=True))

        # Build slow Jacobian M = blockdiag(M_1,...,M_m) where M_j = diag(p_I) - t_I p_I^T / D_j
        # and J_n = N_cyc * diag(c) * M (with sum dU_i = 0)
        # To stay polynomial over ZZ[p,t,c], scale M_j by D_j, OR clear D = prod D_j!
        D_list = []
        M_scaled = sp.zeros(n, n)
        offset = 0
        for kj in part:
            Dj = 1 + sum(t[offset + s] for s in range(kj))
            D_list.append(Dj)
            for i in range(kj):
                for l in range(kj):
                    if i == l:
                        M_scaled[offset + i, offset + l] = p[offset + i] * (Dj - t[offset + i])
                    else:
                        M_scaled[offset + i, offset + l] = -t[offset + i] * p[offset + l]
            offset += kj

        D_prod = sp.prod(D_list)
        # J_n * D_prod: wait, M_j has 1/D_j, so D_j * M_j is polynomial; let's work with rational J_slow directly via DomainMatrix over QQ(p,t,c)?
        # Better: build the exact slow matrix J_red = P_el * N_cyc * diag(c) * M * L_el over frac field, OR
        # clear denominator: let D_j_inv_mult = prod_{l != j} D_l so D_prod * J_n is polynomial!
        M_cleared = sp.zeros(n, n)
        offset = 0
        for j, kj in enumerate(part):
            other_D = sp.prod(D_list[l] for l in range(m) if l != j)
            for i in range(kj):
                for l in range(kj):
                    M_cleared[offset + i, offset + l] = M_scaled[offset + i, offset + l] * other_D
            offset += kj

        N_cyc = sp.zeros(n, n)
        for i in range(n):
            N_cyc[i, i] = -1
            N_cyc[i, (i - 1) % n] = 1
        J_n_cleared = N_cyc * sp.diag(*c) * M_cleared  # equals D_prod * J_n

        # Restrict to sum dU_i = 0 (eliminate U_n)
        L_el = sp.zeros(n, n - 1)
        P_el = sp.zeros(n - 1, n)
        for i in range(n - 1):
            L_el[i, i] = 1
            L_el[n - 1, i] = -1
            P_el[i, i] = 1
        J_red_cleared = P_el * J_n_cleared * L_el  # = D_prod * J_{n-1}

        # charpoly of D_prod * J_{n-1} at mu = D_prod * lam:
        # D_prod^n * lam * det(lam * I - J_{n-1}) = D_prod * (mu * det(mu*I - D_prod*J_{n-1})) / ...
        # Specifically: D_prod^{n-1} * det(lam*I - J_{n-1}) = det(D_prod*lam*I - D_prod*J_{n-1}).
        # Let's check: D_prod * lam * det(lam*I - J_{n-1}) == prod tilde_L_j - prod tilde_N_j!
        # Multiply both sides by D_prod^{n-1}:
        # lam * det(D_prod*lam*I - J_red_cleared) == D_prod^{n-2} * (prod tilde_L_j - prod tilde_N_j) -> wait:
        # lhs = D_prod^{n-1} * (D_prod * lam * det(lam*I - J)) = (D_prod * lam) * det(D_prod*lam*I - J_red_cleared)!
        R_poly = sp.ZZ.poly_ring(*(p + t + c))
        dm = DomainMatrix.from_Matrix(J_red_cleared, fmt="dense").convert_to(R_poly)
        cp = dm.charpoly()  # coeffs of det(mu*I - J_red_cleared) in mu
        mu = sp.Symbol("mu")
        # Substitute mu = D_prod * lam -> check directly in R_poly[lam]:
        D_prod_e = R_poly.from_sympy(D_prod)
        # det(lam*D_prod*I - J_red_cleared) = sum_k cp[k] * (D_prod * lam)^(n-1-k)
        lhs_coeffs = []
        deg = n - 1
        for k, ck in enumerate(cp):
            lhs_coeffs.append(ck * (D_prod_e ** (deg - k)))
        lhs_coeffs.append(R_poly.zero)  # multiply by lam
        # Wait: we multiplied by lam, and to match D_prod * lam * det = D_prod * (prod L - prod N),
        # lhs above is lam * D_prod^{n-1} * det(lam*I - J) = D_prod^{n-2} * (D_prod * lam * det(lam*I - J)).
        # So lhs_p == D_prod^{n-2} * (prod L - prod N)!
        lhs_p = sp.Poly.from_list(lhs_coeffs, lam, domain=R_poly)

        L_prod_p = sp.Poly(1, lam, domain=R_poly)
        N_prod_p = sp.Poly(1, lam, domain=R_poly)
        offset = 0
        for kj in part:
            Lj, Nj = closed_form_slow_LN(kj, p[offset : offset + kj], t[offset : offset + kj], c[offset : offset + kj], lam)
            L_prod_p = L_prod_p * sp.Poly(Lj, lam, domain=R_poly)
            N_prod_p = N_prod_p * sp.Poly(Nj, lam, domain=R_poly)
            offset += kj
        rhs_p = sp.Poly(D_prod ** (n - 2), lam, domain=R_poly) * (L_prod_p - N_prod_p)
        assert lhs_p == rhs_p, f"Slow factorization failed for {part}!"
        dt = time.time() - t0
        print(f"  slow {part} (dim={n-1}): D_prod*lam*det(lam*I - J_slow) == prod L_tilde - prod N_tilde exact! ({dt:.2f}s)")
        results.append({"partition": list(part), "dim": n - 1, "exact_identity": True, "elapsed_s": round(dt, 3)})
    return results


def certify_slow_222_threshold():
    print("\n=== 3. Certifying 2+2+2 slow-limit exact threshold witnesses (T2 Routh) ===")
    from certify_k3_abab_and_rhp import routh_first_col
    lam = sp.Symbol("lam")

    def slow_222_routh(p1s, p2s, t1s, t2s, rhos, c2s):
        L_prod = sp.Integer(1)
        N_prod = sp.Integer(1)
        for j in range(3):
            c2 = sp.Rational(c2s[j])
            c1 = sp.Rational(rhos[j]) * c2
            p1, p2 = sp.Rational(p1s[j]), sp.Rational(p2s[j])
            t1, t2 = sp.Rational(t1s[j]), sp.Rational(t2s[j])
            D = 1 + t1 + t2
            k = c1 * c2 * p1 * p2
            a = c1 * p1 * (1 + t2) + c1 * t1 * p2 + c2 * p2 * (1 + t1)
            w = c2 * t2 * p1
            L_prod *= (D * lam**2 + a * lam + k)
            N_prod *= (k - w * lam)
        poly = sp.Poly(sp.expand((L_prod - N_prod) / lam), lam)
        coeffs = poly.all_coeffs()
        fc = routh_first_col(coeffs)
        signs = [1 if x > 0 else (-1 if x < 0 else 0) for x in fc]
        deg = len(coeffs) - 1
        c0 = mp.mpf(int(coeffs[0].p)) / mp.mpf(int(coeffs[0].q))
        comp = mp.zeros(deg, deg)
        for j in range(deg):
            comp[0, j] = -(mp.mpf(int(coeffs[j + 1].p)) / mp.mpf(int(coeffs[j + 1].q))) / c0
        for j in range(1, deg):
            comp[j, j - 1] = mp.mpf(1)
        roots, _ = mp.eig(comp)
        roots = sorted(roots, key=lambda z: float(mp.re(z)))
        return signs, [(float(mp.re(z)), float(mp.im(z))) for z in roots[-2:]]

    # Witness 1: rhos = (1/2, 2, 2) -> prod(rhos) = 2 > 1, yet UNSTABLE!
    # Arm 1 (rho=1/2): lag near pi, gain -> 2 (theta_2 large, p2 small, theta_1 tiny, p1 near 1)
    # Arms 2, 3 (rho=2): lag near pi/2, gain -> 1/sqrt(2) (theta_2 large, p2 small, theta_1 tiny, p1 near 1, c2 chosen for frequency match!)
    # Let's optimize numerically first to grab exact parameter point for (1/2, 2, 2) and (32/100, 1000, 1000)!
    from scipy.optimize import minimize
    rng = np.random.default_rng(222)

    def find_slow_wit(rhos, target_w=1.0):
        # Directly optimize over (p1,p2,t1,t2,c2) for 3 arms
        def obj(z):
            P_L = np.array([1.0])
            P_N = np.array([1.0])
            for j, rho in enumerate(rhos):
                zz = z[5 * j : 5 * (j + 1)]
                p1 = 1 / (1 + np.exp(-np.clip(zz[0], -14, 14)))
                p2 = 1 / (1 + np.exp(-np.clip(zz[1], -14, 14)))
                t1 = np.exp(np.clip(zz[2], -14, 14))
                t2 = np.exp(np.clip(zz[3], -14, 14))
                c2 = 1.0 if j == 0 else np.exp(np.clip(zz[4], -14, 14))
                c1 = rho * c2
                D = 1 + t1 + t2
                k = c1 * c2 * p1 * p2
                a = c1 * p1 * (1 + t2) + c1 * t1 * p2 + c2 * p2 * (1 + t1)
                w = c2 * t2 * p1
                P_L = np.convolve(P_L, [D, a, k])
                P_N = np.convolve(P_N, [0.0, -w, k])
            P = P_L - P_N
            roots = np.roots(P[:-1])
            return -float(np.max(roots.real) / (np.mean(np.abs(roots)) + 1e-12))

        best = -1e9
        best_z = None
        for _ in range(40):
            res = minimize(obj, rng.uniform(-7, 7, size=15), method="Powell", options={"maxiter": 1500})
            if -res.fun > best:
                best = -float(res.fun)
                best_z = res.x
        p1s, p2s, t1s, t2s, c2s = [], [], [], [], []
        for j in range(3):
            zz = best_z[5 * j : 5 * (j + 1)]
            p1s.append(sp.Rational(float(f"{1 / (1 + np.exp(-np.clip(zz[0], -14, 14))):.4g}")))
            p2s.append(sp.Rational(float(f"{1 / (1 + np.exp(-np.clip(zz[1], -14, 14))):.4g}")))
            t1s.append(sp.Rational(float(f"{np.exp(np.clip(zz[2], -14, 14)):.4g}")))
            t2s.append(sp.Rational(float(f"{np.exp(np.clip(zz[3], -14, 14)):.4g}")))
            c2s.append(sp.Integer(1) if j == 0 else sp.Rational(float(f"{np.exp(np.clip(zz[4], -14, 14)):.4g}")))
        return p1s, p2s, t1s, t2s, c2s

    out = {}
    # Witness 1: prod > 1 unbalanced (1/2, 2, 2) via Powell
    p1s, p2s, t1s, t2s, c2s = find_slow_wit([0.5, 2.0, 2.0])
    signs1, top_roots1 = slow_222_routh(p1s, p2s, t1s, t2s, (sp.Rational(1, 2), sp.Integer(2), sp.Integer(2)), c2s)
    print(f"  2+2+2 slow prod_gt1_unbalanced rhos=['1/2', '2', '2']: Routh signs={signs1}, top roots={top_roots1}")
    assert any(s < 0 for s in signs1)
    out["prod_gt1_unbalanced"] = {"rhos": ["1/2", "2", "2"], "routh_signs": signs1, "top_roots": top_roots1}

    # Witness 2: below cos^5(pi/5) ~= 0.34657 at rhos=(8/25, 1000, 1000) via exact asymptotic construction!
    # th = pi/5, tan(th) ~ 0.72654, w = 0.32 * tan(th) ~ 0.2325, c2_23 = 0.32 * 10000 = 3200
    rhos2 = (sp.Rational(8, 25), sp.Integer(1000), sp.Integer(1000))
    p1s2 = [sp.Rational(999999, 1000000), sp.Rational(1, 10000000), sp.Rational(1, 10000000)]
    p2s2 = [sp.Rational(1, 1000000), sp.Rational(999999, 1000000), sp.Rational(999999, 1000000)]
    t1s2 = [sp.Rational(1, 1000000)] * 3
    t2s2 = [sp.Integer(10000)] * 3
    c2s2 = [sp.Integer(1), sp.Integer(3200), sp.Integer(3200)]
    signs2, top_roots2 = slow_222_routh(p1s2, p2s2, t1s2, t2s2, rhos2, c2s2)
    print(f"  2+2+2 slow below_cos5 rhos=['8/25', '1000', '1000']: Routh signs={signs2}, top roots={top_roots2}")
    assert any(s < 0 for s in signs2)
    out["below_cos5"] = {"rhos": ["8/25", "1000", "1000"], "routh_signs": signs2, "top_roots": top_roots2}
    return out


def main():
    t0 = time.time()
    out = {}
    out["k1_k2"] = certify_k1_and_k2()
    out["slow_factorization"] = verify_slow_factorization()
    out["slow_222"] = certify_slow_222_threshold()
    out["elapsed_s"] = round(time.time() - t0, 3)

    out_path = Path(__file__).parent / "data" / "k1_k2_and_slow_T2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
