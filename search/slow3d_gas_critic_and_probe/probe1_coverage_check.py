"""
Compare explicit closed-form T2 coverage of Wave 7C Theorem 4 (R_W1) vs our new R_{11rr} T2 formulas
across the 200 Wave 7C instances and across a broad 4-parameter asymmetric sweep.
"""
import json
import math
from fractions import Fraction
from pathlib import Path
import numpy as np


def r_w1_check(params):
    c = [float(Fraction(x)) for x in params["c"]]
    Kd = [float(Fraction(x)) for x in params["Kd"]]
    Kt = float(Fraction(params["Kt"]))
    Ft = float(Fraction(params["Ft"]))
    S = float(Fraction(params["S"]))
    if c[0] < c[1] or c[2] < c[3]:
        return False
    EminK = Kt / (1.0 + S / min(Kd[0], Kd[1]))
    EminF = Ft / (1.0 + S / min(Kd[2], Kd[3]))
    phi_p = [Kt / (Kd[0] + Kt), Kt / (Kd[1] + Kt), Ft / (Kd[2] + Ft), Ft / (Kd[3] + Ft)]
    phi_m = [EminK / (Kd[0] + EminK), EminK / (Kd[1] + EminK), EminF / (Kd[2] + EminF), EminF / (Kd[3] + EminF)]
    cond1 = c[1] * phi_p[0] <= min(c[2] * phi_m[2], (c[2] + c[3]) * phi_m[3])
    cond2 = c[3] * phi_p[2] <= min(c[0] * phi_m[0], (c[0] + c[1]) * phi_m[1])
    return cond1 and cond2


def r_11rr_magic_check(params):
    """
    Checks our explicit T2 theorem for r = (rhoK-1)/(rhoK+1) OR r = (rhoF+1)/(rhoF-1).
    """
    c = [float(Fraction(x)) for x in params["c"]]
    Kd = [float(Fraction(x)) for x in params["Kd"]]
    Kt = float(Fraction(params["Kt"]))
    Ft = float(Fraction(params["Ft"]))
    S = float(Fraction(params["S"]))
    rhoK = c[0] / c[1]
    rhoF = c[2] / c[3]
    if rhoK < 1.0 or rhoF < 1.0:
        return False

    EminK = Kt / (1.0 + S / min(Kd[0], Kd[1]))
    EminF = Ft / (1.0 + S / min(Kd[2], Kd[3]))
    phi_p = [Kt / (Kd[0] + Kt), Kt / (Kd[1] + Kt), Ft / (Kd[2] + Ft), Ft / (Kd[3] + Ft)]
    phi_m = [EminK / (Kd[0] + EminK), EminK / (Kd[1] + EminK), EminF / (Kd[2] + EminF), EminF / (Kd[3] + EminF)]

    K_lb = min(c[0] * phi_m[0], (c[0] + c[1]) * phi_m[1])
    F_lb = min(c[2] * phi_m[2], (c[2] + c[3]) * phi_m[3])

    # Branch A: r = (rhoK - 1)/(rhoK + 1), requires rhoK > 1
    ok_A = False
    if rhoK > 1.0:
        c34_ok = (rhoK - 1.0) * K_lb > (c[2] + rhoK * c[3]) * phi_p[2]
        c23_24_ok = (Kd[0] <= Kd[1]) or (c[0] ** 2 * phi_m[0] >= c[1] ** 2 * phi_p[1])
        ok_A = c34_ok and c23_24_ok

    # Branch B: r = (rhoF + 1)/(rhoF - 1), requires rhoF > 1
    ok_B = False
    if rhoF > 1.0:
        c12_ok = (rhoF - 1.0) * F_lb > (c[0] + rhoF * c[1]) * phi_p[0]
        c23_24_ok = (Kd[2] <= Kd[3]) or (c[2] ** 2 * phi_m[2] >= c[3] ** 2 * phi_p[3])
        ok_B = c12_ok and c23_24_ok

    return ok_A or ok_B


def r_11rr_general_explicit_check(params):
    """
    Checks explicit T2 sufficient interval for ANY r in (0, 1) or r > 1 using
    elementary arm bounds: theta_i <= Theta_i := S * Kd_i / (Kd_i + Emin)^2.
    For r in (0, 1):
      - C12 (pure K): (1-r)/(1+r) >= Theta2 / (rhoK * (1 + Theta2))   [or with 2*F_lb!]
      - C14, C13_-+, C13_-- (pure K): (1-r)/(1+r) <= (1 + Theta1) / (rhoK * Theta1)
      - C23, C24 (pure K): check worst-case corner in theta <= Theta, or (1+r)*(c1*phi1^- - (1-r)/(1+r)*c2*phi2^+) >= 0
      - C34: 2*r*K_lb > ((1-r)*c3 + (1+r)*c4)*phi3^+
    """
    c = [float(Fraction(x)) for x in params["c"]]
    Kd = [float(Fraction(x)) for x in params["Kd"]]
    Kt = float(Fraction(params["Kt"]))
    Ft = float(Fraction(params["Ft"]))
    S = float(Fraction(params["S"]))
    rhoK = c[0] / c[1]
    rhoF = c[2] / c[3]
    EminK = Kt / (1.0 + S / min(Kd[0], Kd[1]))
    EminF = Ft / (1.0 + S / min(Kd[2], Kd[3]))
    phi_p = [Kt / (Kd[0] + Kt), Kt / (Kd[1] + Kt), Ft / (Kd[2] + Ft), Ft / (Kd[3] + Ft)]
    phi_m = [EminK / (Kd[0] + EminK), EminK / (Kd[1] + EminK), EminF / (Kd[2] + EminF), EminF / (Kd[3] + EminF)]
    # Tighter Theta_i: since C_i <= E_t - E_min, U_i <= (E_t - E_min)/phi_i^-, or U_i <= S:
    Th = [
        min(S, (Kt - EminK) / phi_m[0]) * Kd[0] / (Kd[0] + EminK) ** 2,
        min(S, (Kt - EminK) / phi_m[1]) * Kd[1] / (Kd[1] + EminK) ** 2,
        min(S, (Ft - EminF) / phi_m[2]) * Kd[2] / (Kd[2] + EminF) ** 2,
        min(S, (Ft - EminF) / phi_m[3]) * Kd[3] / (Kd[3] + EminF) ** 2,
    ]
    K_lb = min(c[0] * phi_m[0], (c[0] + c[1]) * phi_m[1])
    F_lb = min(c[2] * phi_m[2], (c[2] + c[3]) * phi_m[3])

    # Test grid of r in (0, 1] and [1, inf) using explicit arm bounds
    for r in np.logspace(-5, 5, 1001):
        if r <= 1.0:
            # F-arm lower bounds for C12, C14, C23, C24, C13 (all >= 0 for F, and C12 has 2*F_lb)
            # C34: 2*r*K_lb + min_F ((r-1)*al3 - (r+1)*al4p)
            # min_F ((r-1)*al3 - (r+1)*al4p) >= -((1-r)*c3 + (1+r)*c4) * phi3^+ (attained conservatively; wait: more tightly, (r-1)*c3*phi3*(1+th4)/DF - (r+1)*c4*phi3*th4/DF = phi3 * [-(1-r)*c3 - ((1-r)*c3 + (1+r)*c4)*th4]/(1+th3+th4) >= -phi3^+ * max((1-r)*c3, ((1-r)*c3 + (1+r)*c4)*Th4/(1+Th4)) )
            f34_min = -phi_p[2] * max((1 - r) * c[2], ((1 - r) * c[2] + ((1 - r) * c[2] + (1 + r) * c[3]) * Th[3]) / (1 + Th[3]))
            if 2 * r * K_lb + f34_min <= 0:
                continue
            # C12 K-part: (1-r)*al1 - (1+r)*al2p = phi1 * [(1-r)*c1 + ((1-r)*c1 - (1+r)*c2)*th2]/(1+th1+th2)
            # Worst over th1 in [0, Th1], th2 in [0, Th2]:
            num12_min = min((1 - r) * c[0], (1 - r) * c[0] + ((1 - r) * c[0] - (1 + r) * c[1]) * Th[1])
            if num12_min >= 0:
                k12_min = phi_m[0] * num12_min / (1 + Th[0] + Th[1])
            else:
                k12_min = phi_p[0] * num12_min / (1 + Th[1])
            if k12_min + 2 * F_lb <= 0:
                continue
            # C14, C13_-+, C13_-- K-part: (r+1)*al2 - (1-r)*al1p = phi2 * [(r+1)*c2 + ((r+1)*c2 - (1-r)*c1)*th1]/(1+th1+th2)
            num14_min = min((r + 1) * c[1], (r + 1) * c[1] + ((r + 1) * c[1] - (1 - r) * c[0]) * Th[0])
            if num14_min <= 0:
                f14_min = (1 - r) * c[3] * phi_m[3] / (1 + Th[2] + Th[3])
                k14_min = phi_p[1] * num14_min / (1 + Th[0])
                if k14_min + f14_min <= 0:
                    continue
            # C23 and C24 K-parts: check linear-fractional minimum over (th1, th2) in [0, Th1]x[0, Th2] (only 4 corners!)
            ok_23_24 = True
            f23_min = (r + 1) * c[3] * phi_m[3] / (1 + Th[2] + Th[3])
            f24_min = min((r + 1) * c[2] * phi_m[2], (1 - r) * c[3] * phi_m[3]) / (1 + Th[2] + Th[3])
            for th1 in (0.0, Th[0]):
                for th2 in (0.0, Th[1]):
                    D = 1 + th1 + th2
                    # Worst phi1, phi2 for C23, C24:
                    p1_coef_23 = (r + 1) * c[0] * (1 + th2) - (r + 1) * c[1] * th2
                    p2_coef_23 = (r + 1) * c[0] * th1 + (r - 1) * c[1] * (1 + th1)
                    k23 = ((phi_m[0] if p1_coef_23 >= 0 else phi_p[0]) * p1_coef_23 +
                           (phi_m[1] if p2_coef_23 >= 0 else phi_p[1]) * p2_coef_23) / D
                    p1_coef_24 = (r + 1) * c[0] * (1 + th2) + (r - 1) * c[1] * th2
                    p2_coef_24 = (r + 1) * c[0] * th1 + (r - 1) * c[1] * (1 + th1)
                    k24 = ((phi_m[0] if p1_coef_24 >= 0 else phi_p[0]) * p1_coef_24 +
                           (phi_m[1] if p2_coef_24 >= 0 else phi_p[1]) * p2_coef_24) / D
                    if k23 + f23_min <= 0 or k24 + f24_min <= 0:
                        ok_23_24 = False
                        break
                if not ok_23_24:
                    break
            if ok_23_24:
                return True
        else:
            # By symmetry swap K <-> F and replace r by 1/r:
            rr = 1.0 / r
            k12_min = -phi_p[0] * max((1 - rr) * c[0], ((1 - rr) * c[0] + ((1 - rr) * c[0] + (1 + rr) * c[1]) * Th[1]) / (1 + Th[1]))
            if 2 * rr * F_lb + k12_min <= 0:
                continue
            num34_min = min((1 - rr) * c[2], (1 - rr) * c[2] + ((1 - rr) * c[2] - (1 + rr) * c[3]) * Th[3])
            if num34_min >= 0:
                f34_min = phi_m[2] * num34_min / (1 + Th[2] + Th[3])
            else:
                f34_min = phi_p[2] * num34_min / (1 + Th[3])
            if f34_min + 2 * K_lb <= 0:
                continue
            num23_min = min((rr + 1) * c[3], (rr + 1) * c[3] + ((rr + 1) * c[3] - (1 - rr) * c[2]) * Th[2])
            if num23_min <= 0:
                k23_min = (1 - rr) * c[1] * phi_m[1] / (1 + Th[0] + Th[1])
                f23_min = phi_p[3] * num23_min / (1 + Th[2])
                if f23_min + k23_min <= 0:
                    continue
            ok_14_24 = True
            k14_min = (rr + 1) * c[1] * phi_m[1] / (1 + Th[0] + Th[1])
            k24_min = min((rr + 1) * c[0] * phi_m[0], (1 - rr) * c[1] * phi_m[1]) / (1 + Th[0] + Th[1])
            for th3 in (0.0, Th[2]):
                for th4 in (0.0, Th[3]):
                    D = 1 + th3 + th4
                    p3_coef_14 = (rr + 1) * c[2] * (1 + th4) - (rr + 1) * c[3] * th4
                    p4_coef_14 = (rr + 1) * c[2] * th3 + (rr - 1) * c[3] * (1 + th3)
                    f14 = ((phi_m[2] if p3_coef_14 >= 0 else phi_p[2]) * p3_coef_14 +
                           (phi_m[3] if p4_coef_14 >= 0 else phi_p[3]) * p4_coef_14) / D
                    p3_coef_24 = (rr + 1) * c[2] * (1 + th4) + (rr - 1) * c[3] * th4
                    p4_coef_24 = (rr + 1) * c[2] * th3 + (rr - 1) * c[3] * (1 + th3)
                    f24 = ((phi_m[2] if p3_coef_24 >= 0 else phi_p[2]) * p3_coef_24 +
                           (phi_m[3] if p4_coef_24 >= 0 else phi_p[3]) * p4_coef_24) / D
                    if f14 + k14_min <= 0 or f24 + k24_min <= 0:
                        ok_14_24 = False
                        break
                if not ok_14_24:
                    break
            if ok_14_24:
                return True
    return False


def main():
    with open(Path(__file__).resolve().parents[2] / "search/slow3d_gas_proof/data/instances_cert.json") as f:
        data = json.load(f)

    cnt_w1 = sum(r_w1_check(e["params"]) for e in data)
    cnt_magic = sum(r_11rr_magic_check(e["params"]) for e in data)
    cnt_gen = sum(r_11rr_general_explicit_check(e["params"]) for e in data)
    w1_weak = sum(r_w1_check(e["params"]) for e in data if e["label"].startswith("weak"))
    w1_gen = sum(r_w1_check(e["params"]) for e in data if not e["label"].startswith("weak"))
    m_weak = sum(r_11rr_magic_check(e["params"]) for e in data if e["label"].startswith("weak"))
    m_gen = sum(r_11rr_magic_check(e["params"]) for e in data if not e["label"].startswith("weak"))
    g_weak = sum(r_11rr_general_explicit_check(e["params"]) for e in data if e["label"].startswith("weak"))
    g_gen = sum(r_11rr_general_explicit_check(e["params"]) for e in data if not e["label"].startswith("weak"))

    print("=== Closed-Form Explicit T2 Coverage on Wave 7C's 200 Instances ===")
    print(f"R_W1 (Wave 7C Thm 4):            {cnt_w1}/200 (weak: {w1_weak}/100, general: {w1_gen}/100)")
    print(f"R_11rr (magic r=(rho-1)/(rho+1)): {cnt_magic}/200 (weak: {m_weak}/100, general: {m_gen}/100)")
    print(f"R_11rr (explicit Th-bound r):    {cnt_gen}/200 (weak: {g_weak}/100, general: {g_gen}/100)")

    # Also test symmetric/asymmetric arm-ratio sweep: c2=1, c1=rhoK, c3=rhoF*s, c4=s for s in [1e-4, 1e4]!
    print("\n=== Asymmetric Arm-Scale Sweep (Kd=1, Kt=Ft=1, S=1, c2=1, c4=s) ===")
    for s in [1e-4, 1e-2, 1.0, 1e2, 1e4]:
        for (rhoK, rhoF) in [(1.0, 1.0), (2.0, 1.0), (5.0, 1.0), (10.0, 1.0), (5.0, 5.0)]:
            p = {
                "c": [str(rhoK), "1", str(rhoF * s), str(s)],
                "Kd": ["1", "1", "1", "1"],
                "Kt": "1", "Ft": "1", "S": "1",
            }
            print(f"  s={s:7.1e} rho=({rhoK},{rhoF}): R_W1={r_w1_check(p)!s:5s}, R_magic={r_11rr_magic_check(p)!s:5s}, R_Th={r_11rr_general_explicit_check(p)!s:5s}")


if __name__ == "__main__":
    main()
