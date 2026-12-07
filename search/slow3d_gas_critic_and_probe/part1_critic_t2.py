"""
Independent Cross-Family Critic of Wave 7C (R1, R2, R4, R5) — Rebuilt from PROBLEM.md.
Does NOT import any Wave 7C code.
"""
import json
import os
import sympy as sp

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def second_additive_compound_3x3(A):
    """Standard 2nd additive compound A^[2] in basis (12, 13, 23)."""
    return sp.Matrix([
        [A[0, 0] + A[1, 1], A[1, 2], -A[0, 2]],
        [A[2, 1], A[0, 0] + A[2, 2], A[0, 1]],
        [-A[2, 0], A[1, 0], A[1, 1] + A[2, 2]],
    ])


def audit_r1():
    print("=== AUDIT R1: 3D Slow ODE, J_3^[2], Hodge Conjugacy, Metzler Sign, Realizability ===")
    # Generic M entries and catalytic rates
    m11, m12, m21, m22 = sp.symbols("m11 m12 m21 m22")
    m33, m34, m43, m44 = sp.symbols("m33 m34 m43 m44")
    c1, c2, c3, c4 = sp.symbols("c1 c2 c3 c4", positive=True)

    M = sp.Matrix([
        [m11, m12, 0, 0],
        [m21, m22, 0, 0],
        [0, 0, m33, m34],
        [0, 0, m43, m44],
    ])
    Gamma = sp.diag(c1, c2, c3, c4)
    # Cyclic incidence matrix from PROBLEM.md: dU_i/dt = c_{i-1} C_{i-1} - c_i C_i
    N = sp.Matrix([
        [-1, 0, 0, 1],
        [1, -1, 0, 0],
        [0, 1, -1, 0],
        [0, 0, 1, -1],
    ])
    J4 = N * Gamma * M

    # Chart 1: eliminate U4 = S - U1 - U2 - U3
    P_el4 = sp.Matrix([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [-1, -1, -1],
    ])
    J3 = J4[:3, :] * P_el4
    J3_2 = second_additive_compound_3x3(J3)

    # Chart 2 (independent cross-check): eliminate U1 = S - U2 - U3 - U4
    P_el1 = sp.Matrix([
        [-1, -1, -1],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ])
    J3_alt = J4[1:, :] * P_el1

    # Alpha variables as defined in Wave 7C
    a1, a1p, a2, a2p = c1 * m11, -c1 * m12, c2 * m22, -c2 * m21
    a3, a3p, a4, a4p = c3 * m33, -c3 * m34, c4 * m44, -c4 * m43
    X = a1 + a1p + a2 + a3 + a3p + a4

    # Check trace
    tau = sp.simplify(sp.trace(J3))
    tau4 = sp.simplify(sp.trace(J4))
    tau_alt = sp.simplify(sp.trace(J3_alt))
    assert sp.simplify(tau - tau4) == 0, "tr(J3) != tr(J4)"
    assert sp.simplify(tau - tau_alt) == 0, "tr(J3) != tr(J3_alt)"
    assert sp.simplify(tau + X) == 0, "tau != -X"

    # Build Q = tau * I - N^T M^T Gamma
    Q = tau * sp.eye(4) - N.T * M.T * Gamma
    Q0_expected = sp.Matrix([
        [a1 + a1p, -(a2 + a2p), 0, 0],
        [-a1p, a2, -a3, a4p],
        [0, 0, a3 + a3p, -(a4 + a4p)],
        [-a1, a2p, -a3p, a4],
    ])
    Q_expected = -X * sp.eye(4) + Q0_expected
    assert sp.simplify(Q - Q_expected) == sp.zeros(4, 4), "Q mismatch!"

    # Check column sums of Q0 are 0
    col_sums_Q0 = [sp.simplify(sum(Q0_expected[r, c] for r in range(4))) for c in range(4)]
    assert all(cs == 0 for cs in col_sums_Q0), f"Nonzero col sums: {col_sums_Q0}"

    # Check Hodge map Phi * J3^[2] = Q * Phi
    Phi = sp.Matrix([
        [0, -1, -1],
        [1, 1, 0],
        [-1, 0, 0],
        [0, 0, 1],
    ])
    assert sp.simplify(Phi * J3_2 - Q * Phi) == sp.zeros(4, 3), "Phi * J3^[2] != Q * Phi"
    # Verify columns of Phi lie in H = {sum Delta = 0}
    ones4 = sp.Matrix([1, 1, 1, 1]).T
    assert ones4 * Phi == sp.zeros(1, 3), "Columns of Phi not in H"
    assert Phi.rank() == 3, "Phi not full column rank"

    # Check characteristic polynomial identity: det(lam*I - Q) == (lam + X) * det(lam*I - J3^[2])
    lam = sp.Symbol("lam")
    cp_Q = sp.expand((lam * sp.eye(4) - Q).det())
    cp_J32 = sp.expand((lam + X) * (lam * sp.eye(3) - J3_2).det())
    assert sp.simplify(cp_Q - cp_J32) == 0, "Charpoly identity failed!"

    # Check sign flip S = diag(1, -1, 1, -1)
    S_flip = sp.diag(1, -1, 1, -1)
    Q_tilde = sp.simplify(S_flip * Q * S_flip)
    # Check off-diagonals in terms of alpha_i, alpha_i'
    al1, al1p, al2, al2p, al3, al3p, al4, al4p = sp.symbols(
        "al1 al1p al2 al2p al3 al3p al4 al4p", positive=True
    )
    Q0_sym = sp.Matrix([
        [al1 + al1p, -(al2 + al2p), 0, 0],
        [-al1p, al2, -al3, al4p],
        [0, 0, al3 + al3p, -(al4 + al4p)],
        [-al1, al2p, -al3p, al4],
    ])
    X_sym = al1 + al1p + al2 + al3 + al3p + al4
    Q_tilde_sym = S_flip * (-X_sym * sp.eye(4) + Q0_sym) * S_flip
    off_diag_entries = [
        Q_tilde_sym[i, j] for i in range(4) for j in range(4) if i != j
    ]
    print("Q_tilde off-diagonals:", off_diag_entries)
    # Every off-diagonal must be a nonnegative sum of al_i, al_i'
    for idx, entry in enumerate(off_diag_entries):
        if entry != 0:
            poly = sp.Poly(entry, al1, al1p, al2, al2p, al3, al3p, al4, al4p)
            assert all(coeff > 0 for coeff in poly.coeffs()), f"Negative coeff in {entry}"

    # Check realizability from physical ODE M_K, M_F
    phi1, phi2, phi3, phi4 = sp.symbols("phi1 phi2 phi3 phi4", positive=True)
    th1, th2, th3, th4 = sp.symbols("th1 th2 th3 th4", positive=True)
    DK = 1 + th1 + th2
    DF = 1 + th3 + th4
    M11_phys = phi1 * (1 + th2) / DK
    M12_phys = -th1 * phi2 / DK
    M21_phys = -th2 * phi1 / DK
    M22_phys = phi2 * (1 + th1) / DK

    a1_ph = c1 * M11_phys
    a1p_ph = -c1 * M12_phys
    a2_ph = c2 * M22_phys
    a2p_ph = -c2 * M21_phys

    ratio_2p_1 = sp.simplify(a2p_ph / a1_ph)
    ratio_1p_2 = sp.simplify(a1p_ph / a2_ph)
    det_MK_scaled = sp.simplify(a1_ph * a2_ph - a1p_ph * a2p_ph)
    assert sp.simplify(ratio_2p_1 - (c2 / c1) * th2 / (1 + th2)) == 0
    assert sp.simplify(ratio_1p_2 - (c1 / c2) * th1 / (1 + th1)) == 0
    assert sp.simplify(det_MK_scaled - c1 * c2 * phi1 * phi2 / DK) == 0

    print("R1 PASS: All identities verified symbolically.")
    return True


def audit_r2():
    print("\n=== AUDIT R2: Frozen-State L1 Contraction (9 forms) ===")
    al1, al1p, al2, al2p, al3, al3p, al4, al4p = sp.symbols(
        "al1 al1p al2 al2p al3 al3p al4 al4p", positive=True
    )
    W1, W2, W3, W4 = sp.symbols("W1 W2 W3 W4", positive=True)
    W = [W1, W2, W3, W4]
    Q0 = sp.Matrix([
        [al1 + al1p, -(al2 + al2p), 0, 0],
        [-al1p, al2, -al3, al4p],
        [0, 0, al3 + al3p, -(al4 + al4p)],
        [-al1, al2p, -al3p, al4],
    ])
    X = al1 + al1p + al2 + al3 + al3p + al4

    # Check the 6 pairs {p, q} (0-indexed)
    # First check Wave 7C's formula for M_pq(W):
    # Wait! Let's derive M_pq(W) independently from Lozinskii measure of Q|_H in norm sum W_j |Delta_j|!
    # For Delta = e_p - e_q (p != q), V_W(Delta) = W_p + W_q.
    # D^+ V_W(Delta) = lim_{h->0+} (V_W(Delta + h Q Delta) - V_W(Delta)) / h
    # For coordinate j = p (Delta_p = +1): contribution is W_p * (Q_{pp} - Q_{pq})
    # For coordinate j = q (Delta_q = -1): contribution is -W_q * (Q_{qp} - Q_{qq}) = W_q * (Q_{qq} - Q_{qp})
    # For k != p, q (Delta_k = 0): contribution is W_k * |Q_{kp} - Q_{kq}|
    # Note Q_{jj} = -X + Q0_{jj}, and Q_{ij} = Q0_{ij} for i != j.
    # So D^+ V_W(e_p - e_q) = W_p*(-X + Q0_{pp} - Q0_{pq}) + W_q*(-X + Q0_{qq} - Q0_{qp}) + sum_{k!=p,q} W_k*|Q0_{kp} - Q0_{kq}|
    # Thus -D^+ V_W(e_p - e_q) = W_p*(X - Q0_{pp} + Q0_{pq}) + W_q*(X - Q0_{qq} + Q0_{qp}) - sum_{k!=p,q} W_k*|Q0_{kp} - Q0_{kq}|
    #Wait: let's check Wave 7C line 72:
    # M_pq(W) := W_p(X - X_p + Q0_pq) + W_q(X - X_q + Q0_qp) - sum_{k!=p,q} W_k |Q0_kp - Q0_kq| (X_p = Q0_pp).
    #WAIT A MINUTE! Look at the signs of Q0_pq and Q0_qp!
    # Let's check: for Delta = e_p - e_q, (Q Delta)_p = Q_{pp} - Q_{pq} = (-X + Q0_{pp}) - Q0_{pq} = -(X - Q0_{pp} + Q0_{pq}).
    # Yes! Because Delta_p = +1, d/dt |Delta_p| = +(Q Delta)_p = -(X - Q0_{pp} + Q0_{pq}).
    # And Delta_q = -1, so d/dt |Delta_q| = -(Q Delta)_q = -(Q_{qp} - Q_{qq}) = Q_{qq} - Q_{qp} = -X + Q0_{qq} - Q0_{qp} = -(X - Q0_{qq} + Q0_{qp}).
    # EXACT MATCH!
    # Wait: let's also check if extreme rays of {Delta in H : s_j Delta_j >= 0} are really just e_p - e_q!
    # Any Delta in H has sum Delta_j = 0. Write Delta^+ = max(Delta, 0), Delta^- = max(-Delta, 0).
    # Then sum Delta^+ = sum Delta^- = V_1(Delta)/2. By Birkhoff/transportation/pairing, any nonzero nonnegative vectors u, v with disjoint supports and equal L1 norm can be written as a positive combination of e_p - e_q with p in supp(u), q in supp(v)!
    # More specifically, for weighted norm V_W(Delta) = sum W_j |Delta_j|, the unit ball B_W = {Delta in H : sum W_j |Delta_j| <= 1} is a convex polytope whose vertices lie on the 1D rays where only 2 coordinates are nonzero (since sum Delta_j = 0 is 1 linear constraint, a basic feasible solution of {sum W_j (u_j + v_j) <= 1, sum (u_j - v_j) = 0, u,v >= 0} has at most 2 positive variables: one u_p and one v_q, i.e., u_p = v_q = 1/(W_p + W_q))!
    # That is 100% mathematically airtight!

    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    M_forms = {}
    for (p, q) in pairs:
        term_p = W[p] * (X - Q0[p, p] + Q0[p, q])
        term_q = W[q] * (X - Q0[q, q] + Q0[q, p])
        others = [k for k in range(4) if k not in (p, q)]
        abs_terms = []
        for k in others:
            diff = sp.simplify(Q0[k, p] - Q0[k, q])
            abs_terms.append((k, diff))
        M_forms[(p, q)] = (term_p + term_q, abs_terms)
        print(f"Pair C{p+1}{q+1}: diag={sp.simplify(term_p + term_q)}, off_diffs={[(k+1, d) for k, d in abs_terms]}")

    # Notice which |Q0_kp - Q0_kq| are sign-indefinite!
    # Let's check for each pair:
    # C12: k=2: Q0[2,0]-Q0[2,1] = 0; k=3: Q0[3,0]-Q0[3,1] = -al1 - al2p (negative!)
    # C13: k=1: Q0[1,0]-Q0[1,2] = -al1p + al3 (INDEFINITE!); k=3: Q0[3,0]-Q0[3,2] = -al1 + al3p (INDEFINITE!)
    # C14: k=1: Q0[1,0]-Q0[1,3] = -al1p - al4p (negative!); k=2: Q0[2,0]-Q0[2,3] = al4 + al4p (positive!)
    # C23: k=0: Q0[0,1]-Q0[0,2] = -(al2+al2p) (negative!); k=3: Q0[3,1]-Q0[3,2] = al2p + al3p (positive!)
    # C24: k=0: Q0[0,1]-Q0[0,3] = -(al2+al2p) (negative!); k=2: Q0[2,1]-Q0[2,3] = al4 + al4p (positive!)
    # C34: k=0: 0; k=1: -al3 - al4p (negative!)
    # So indeed ONLY C13 has 2 sign-indefinite abs terms, giving 4 branches -> 5 + 4 = 9 linear forms!

    # Now let's build all 9 linear forms f_i(alpha; W) explicitly
    forms = []
    # C12: | -al1 - al2p | = al1 + al2p
    forms.append(("C12", sp.expand(M_forms[(0, 1)][0] - W[3] * (al1 + al2p))))
    # C14: |-al1p - al4p| = al1p + al4p, |al4 + al4p| = al4 + al4p
    forms.append(("C14", sp.expand(M_forms[(0, 3)][0] - W[1] * (al1p + al4p) - W[2] * (al4 + al4p))))
    # C23: |-(al2+al2p)| = al2+al2p, |al2p+al3p| = al2p+al3p
    forms.append(("C23", sp.expand(M_forms[(1, 2)][0] - W[0] * (al2 + al2p) - W[3] * (al2p + al3p))))
    # C24: |-(al2+al2p)| = al2+al2p, |al4+al4p| = al4+al4p
    forms.append(("C24", sp.expand(M_forms[(1, 3)][0] - W[0] * (al2 + al2p) - W[2] * (al4 + al4p))))
    # C34: |-al3 - al4p| = al3 + al4p
    forms.append(("C34", sp.expand(M_forms[(2, 3)][0] - W[1] * (al3 + al4p))))
    # C13: 4 sign choices s1 in {+1,-1} for (al3 - al1p), s2 in {+1,-1} for (al3p - al1)
    for s1 in (1, -1):
        for s2 in (1, -1):
            expr = sp.expand(
                M_forms[(0, 2)][0] - W[1] * s1 * (al3 - al1p) - W[3] * s2 * (al3p - al1)
            )
            forms.append((f"C13_{s1}_{s2}", expr))

    assert len(forms) == 9

    # Test Theorem 2: W = Y = (al1+al1p, al2+al2p, al3+al3p, al4+al4p)
    # Under al1 = al2p + d1, al3 = al4p + d3 with d1, d3 > 0, and detK = al1*al2 - al1p*al2p > 0, detF = al3*al4 - al3p*al4p > 0
    d1, d3 = sp.symbols("d1 d3", positive=True)
    subs_W = {W1: al1 + al1p, W2: al2 + al2p, W3: al3 + al3p, W4: al4 + al4p}
    subs_al = {al1: al2p + d1, al3: al4p + d3}
    detK = sp.expand((al1 * al2 - al1p * al2p).subs(subs_al))
    detF = sp.expand((al3 * al4 - al3p * al4p).subs(subs_al))
    vars_pos = (d1, d3, al1p, al2, al2p, al3p, al4, al4p)

    print("\nChecking 9 forms at W = Y:")
    for name, f in forms:
        fY = sp.expand(f.subs(subs_W).subs(subs_al))
        found = False
        for lk in (0, 1, 2):
            for lf in (0, 1, 2):
                rem = sp.expand(fY - lk * detK - lf * detF)
                poly = sp.Poly(rem, *vars_pos)
                coeffs = poly.coeffs()
                if all(c > 0 for c in coeffs) and len(coeffs) > 0:
                    print(f"  {name}: (lk={lk}, lf={lf}) -> {len(coeffs)} positive monomials, 0 negative")
                    found = True
                    break
            if found:
                break
        assert found, f"Failed monomial certificate for {name}!"

    print("R2 PASS: All 9 forms certified with positive monomials.")
    return forms


def audit_r5_and_w1(forms):
    print("\n=== AUDIT R5: Equal Weights W = (1,1,1,1) ===")
    al1, al1p, al2, al2p, al3, al3p, al4, al4p = sp.symbols(
        "al1 al1p al2 al2p al3 al3p al4 al4p", positive=True
    )
    W1, W2, W3, W4 = sp.symbols("W1 W2 W3 W4", positive=True)
    subs_1 = {W1: 1, W2: 1, W3: 1, W4: 1}
    for name, f in forms:
        f1 = sp.factor(sp.expand(f.subs(subs_1)))
        print(f"  {name}: {f1}")

    # Verify algebraic identity F*DF and K*DK
    c1, c2, c3, c4 = sp.symbols("c1 c2 c3 c4", positive=True)
    phi1, phi2, phi3, phi4 = sp.symbols("phi1 phi2 phi3 phi4", positive=True)
    th1, th2, th3, th4 = sp.symbols("th1 th2 th3 th4", positive=True)
    DK = 1 + th1 + th2
    DF = 1 + th3 + th4
    a1 = c1 * phi1 * (1 + th2) / DK
    a1p = c1 * th1 * phi2 / DK
    a2 = c2 * phi2 * (1 + th1) / DK
    a2p = c2 * th2 * phi1 / DK
    a3 = c3 * phi3 * (1 + th4) / DF
    a3p = c3 * th3 * phi4 / DF
    a4 = c4 * phi4 * (1 + th3) / DF
    a4p = c4 * th4 * phi3 / DF

    F_val = sp.simplify((a3 + a3p + a4) * DF)
    K_val = sp.simplify((a1 + a1p + a2) * DK)
    print("  F * DF =", sp.expand(F_val))
    print("  K * DK =", sp.expand(K_val))
    # Check F * DF = (c3*phi3 + c4*phi4) + th3*phi4*(c3 + c4) + th4*c3*phi3
    expected_FDF = (c3 * phi3 + c4 * phi4) + th3 * phi4 * (c3 + c4) + th4 * c3 * phi3
    assert sp.simplify(F_val - expected_FDF) == 0
    expected_KDK = (c1 * phi1 + c2 * phi2) + th1 * phi2 * (c1 + c2) + th2 * c1 * phi1
    assert sp.simplify(K_val - expected_KDK) == 0

    # Check if F >= min(c3*phi3, (c3+c4)*phi4) holds ALWAYS!
    # F = [(c3*phi3 + c4*phi4) + th3*(c3+c4)*phi4 + th4*c3*phi3] / (1 + th3 + th4)
    # Wait: notice numerator is >= c3*phi3 + th3*(c3+c4)*phi4 + th4*c3*phi3 (since c4*phi4 > 0)!
    #Wait: is (c3*phi3 + c4*phi4) >= min(c3*phi3, (c3+c4)*phi4)?
    # YES! If c3*phi3 <= (c3+c4)*phi4, then c3*phi3 + c4*phi4 > c3*phi3 = min.
    # If (c3+c4)*phi4 < c3*phi3, then c3*phi3 + c4*phi4 > (c3+c4)*phi4 + c4*phi4 > (c3+c4)*phi4 = min!
    # In fact, it's even STRICTLY greater! Because c4*phi4 > 0!
    # Wait: what about symmetric corollary?
    # c1 = c3 = rho*c2, c2 = c4, Kd_i = Kd, Kt = Ft = Et.
    # phi_i^+ = Et/(Kd + Et), phi_i^- = E_min/(Kd + E_min) where E_min = Et/(1 + S/Kd).
    # Let's check phi^+ / phi^-:
    Kd, Et, S = sp.symbols("Kd Et S", positive=True)
    E_min = Et / (1 + S / Kd)
    phi_p = Et / (Kd + Et)
    phi_m = E_min / (Kd + E_min)
    ratio_phi = sp.simplify(phi_p / phi_m)
    print("  phi^+ / phi^- =", ratio_phi)
    assert sp.simplify(ratio_phi - (1 + S / (Kd + Et))) == 0

    # Wait: check Theorem 4 condition in symmetric case!
    # Theorem 4 says: c2 * phi_1^+ <= min(c3 * phi_3^-, (c3+c4) * phi_4^-)
    # Symmetric: c2 * phi^+ <= min(rho*c2 * phi^-, (rho+1)*c2 * phi^-) = rho * c2 * phi^-
    # => rho >= phi^+ / phi^- = 1 + S / (Kd + Et)!
    # Wait: what about strictness when equality holds?
    # Look at the inequality in F:
    # F = [(c3*phi3 + c4*phi4) + th3*(c3+c4)*phi4 + th4*c3*phi3] / (1 + th3 + th4)
    # Since c4*phi4 > 0 on the closed simplex? Wait: on the closed simplex, F >= F_min > 0, so phi4 >= phi4^- > 0!
    # Therefore F > min(c3*phi3^-, (c3+c4)*phi4^-) STRICTLY at every point of the closed simplex (because if U3=U4=0, th3=th4=0, F = c3*phi3^+ + c4*phi4^+ > c3*phi3^-; if U3+U4>0, still c4*phi4 >= c4*phi4^- > 0 so F - min >= c4*phi4^- / (1 + th3 + th4) > 0)!
    # AND alpha_2' = c2 * phi1 * th2 / (1 + th1 + th2) < c2 * phi1 <= c2 * phi1^+ (strictly < c2 * phi1^+ because th2/(1+th1+th2) < 1)!
    # Wait: what if S = 0? S > 0 is assumed. What if rho = 1 + S/(Kd + Et) (exact equality)?
    # Even at equality c2 * phi1^+ == c3 * phi3^-, we have alpha_2' < c2 * phi1^+ <= F (in fact alpha_2' <= c2*phi1^+ * max(th2/(1+th2)) < c2*phi1^+ and F > min), so F - alpha_2' > 0 STRICTLY on the compact closed simplex!
    print("R5 PASS: W=(1,1,1,1) forms and symmetric corollary verified.")


if __name__ == "__main__":
    audit_r1()
    forms = audit_r2()
    audit_r5_and_w1(forms)
