"""
Verify the exact T2 theorem for W = (1, 1, r, r) and measure how much it widens R_W1.
"""
import sympy as sp
import numpy as np


def verify_t2_theorems():
    print("=== Verifying Exact T2 Theorems for W = (1, 1, r, r) ===")
    c1, c2, c3, c4 = sp.symbols("c1 c2 c3 c4", positive=True)
    phi1, phi2, phi3, phi4 = sp.symbols("phi1 phi2 phi3 phi4", positive=True)
    th1, th2, th3, th4 = sp.symbols("th1 th2 th3 th4", positive=True)
    dK, dF = sp.symbols("dK dF", positive=True)  # c1 = c2 + dK, c3 = c4 + dF
    r = sp.Symbol("r", positive=True)
    DK = 1 + th1 + th2
    DF = 1 + th3 + th4

    al1 = c1 * phi1 * (1 + th2) / DK
    al1p = c1 * th1 * phi2 / DK
    al2 = c2 * phi2 * (1 + th1) / DK
    al2p = c2 * th2 * phi1 / DK
    al3 = c3 * phi3 * (1 + th4) / DF
    al3p = c3 * th3 * phi4 / DF
    al4 = c4 * phi4 * (1 + th3) / DF
    al4p = c4 * th4 * phi3 / DF

    forms = {
        "C12": (1 - r) * al1 - (1 + r) * al2p + 2 * (al3 + al3p + al4),
        "C34": 2 * r * (al1 + al1p + al2) + (r - 1) * al3 - (r + 1) * al4p,
        "C14": (r - 1) * al1p + (r + 1) * al2 + (r + 1) * (al3 + al3p) + (1 - r) * al4 - (r + 1) * al4p,
        "C23": (r + 1) * (al1 + al1p) + (r - 1) * al2 - (r + 1) * al2p + (1 - r) * al3p + (r + 1) * al4,
        "C24": (r + 1) * (al1 + al1p) + (r - 1) * (al2 + al2p) + (r + 1) * (al3 + al3p) + (1 - r) * (al4 + al4p),
        "C13_++": 2 * r * al1 + (r + 1) * (al1p + al2) + (1 - r) * al3p + (r + 1) * al4,
        "C13_+-": (r + 1) * (al1p + al2 + al3p + al4),
        "C13_-+": 2 * r * al1 + (r - 1) * al1p + (r + 1) * al2 + 2 * al3 + (1 - r) * al3p + (r + 1) * al4,
        "C13_--": (r - 1) * al1p + (r + 1) * al2 + 2 * al3 + (r + 1) * (al3p + al4),
    }

    # Case 1: r = (c1 - c2)/(c1 + c2), with c1 = c2 + dK, c3 = c4 + dF
    subs_c = {c1: c2 + dK, c3: c4 + dF}
    r_magic = dK / (2 * c2 + dK)  # = (c1 - c2)/(c1 + c2)
    vars_all = (c2, c4, dK, dF, phi1, phi2, phi3, phi4, th1, th2, th3, th4)

    print("1) Checking r = (rhoK - 1)/(rhoK + 1):")
    for name, f in forms.items():
        expr = sp.expand(sp.together(f.subs(r, r_magic).subs(subs_c) * (2 * c2 + dK) * DK * DF / 2))
        if name in ("C12", "C14", "C13_++", "C13_+-", "C13_-+", "C13_--"):
            poly = sp.Poly(expr, *vars_all)
            coeffs = poly.coeffs()
            assert all(cf > 0 for cf in coeffs), f"{name} has negative coeff!"
            print(f"   {name:7s}: UNCONDITIONALLY POSITIVE ({len(coeffs)} positive monomials, 0 negative)")
        else:
            # Check C23 and C24: subtract F_part (which is positive), inspect K_part
            Kp = sp.expand(sp.cancel(expr.subs({c4: 0, dF: 0}) / DF))
            Fp = sp.expand(sp.cancel(expr - Kp * DF))
            if name == "C34":
                print(f"   {name:7s}: K_part = {sp.factor(Kp)}, F_part/DK = {sp.factor(sp.cancel(Fp / DK))}")
            else:
                assert all(cf > 0 for cf in sp.Poly(Fp, *vars_all).coeffs()), f"{name} Fp negative"
                print(f"   {name:7s}: F_part unconditional (>0); K_part = {sp.factor(Kp)}")

    # Check C23 and C24 K_parts when (c1^2)*phi1 >= c2^2*phi2 (or c1*phi1 >= c2*phi2!)
    # Wait: look at C24 K_part:
    # Let's substitute phi1 = phi2 * (c2/c1)^2 + eps? No, even cleaner:
    # Write C23 K_part and C24 K_part in terms of c1, c2!
    # Earlier we saw:
    # C23 K_part / c2 = (c1^2 - c1*c2)*phi1*th2 + c1^2*phi1 + (c1^2 - c2^2)*phi2*th1 - c2^2*phi2
    # C24 K_part / c2 = (c1^2 - c2^2)*phi1*th2 + c1^2*phi1 + (c1^2 - c2^2)*phi2*th1 - c2^2*phi2
    # Notice BOTH are >= c1^2*phi1 - c2^2*phi2!
    # So if c1^2 * phi1^- >= c2^2 * phi2^+, BOTH C23 and C24 K_parts are >= 0 everywhere!
    # What if c1^2 * phi1^- < c2^2 * phi2^+? Wait: for C34, we ALREADY need (c1-c2)*K > c3*phi3 + rhoK*c4*phi4*...
    # Let's check: does C23/C24 ever bind before C34? Sometimes if Kd1 >> Kd2 (so phi1 << phi2)!
    # Even better: what is the EXACT K_part lower bound?
    # K_part(C23) >= (c1^2 * phi1^- - c2^2 * phi2^+) * ... wait: if c1^2 * phi1^- >= c2^2 * phi2^+, it's >= 0!
    # Otherwise, we have F_part of C23 >= c4*phi4^- ... and F_part of C24 >= min(...)!

    # Case 2: What about weak/moderate sequestration at rho_K = 1, rho_F = 1, or general r in (0, 1)?
    # Let's test! If c1, c2 >> c3, c4 AND rho_K = 1, rho_F = 1:
    # Can (1, 1, r, r) work when rho_K = 1, rho_F = 1 and K >> F?
    # Check C34: 2*r*K + (r-1)*al3 - (r+1)*al4p. If r ~ F/K << 1, C34 needs r > (al3 + al4p)/(2K).
    # Check C12: (1-r)*al1 - (1+r)*al2p + 2*F. If th2 is small (th2 < 1), (1-r)*al1 - (1+r)*al2p ~ (1 - th2/(1+th2))*al1 > 0!
    # Check C14: -(1-r)*al1p + (1+r)*al2 + ... If th1 is small, al1p < al2!
    # Check C24: (1+r)*(al1+al1p) - (1-r)*(al2+al2p) + ...
    # Aha! At rho_K = 1, if c1 = c2 and phi1 == phi2 (e.g. Kd1 == Kd2), then al1 + al1p - al2 - al2p = c1*phi1*(1+th2+th1-1-th1-th2)/DK = 0!!
    # Wait: check that! If Kd1 == Kd2 and c1 == c2, then al1 + al1p == al2 + al2p IDENTICALLY?!
    phi = sp.Symbol("phi", positive=True)
    diff_24 = sp.simplify(((al1 + al1p) - (al2 + al2p)).subs({c1: c2, phi1: phi, phi2: phi}))
    print(f"\n2) Identity at c1=c2, Kd1=Kd2: (al1+al1p) - (al2+al2p) = {diff_24}!")
    diff_23 = sp.simplify(((al1 + al1p - al2p) - al2).subs({c1: c2, phi1: phi, phi2: phi}))
    print(f"   Identity at c1=c2, Kd1=Kd2: (al1+al1p-al2p) - al2 = {diff_23}!")


if __name__ == "__main__":
    verify_t2_theorems()
