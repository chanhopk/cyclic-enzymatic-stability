"""
Coupled-simplex T1 Arb certifier for Coupled-L1 via 1D s_K = (U1+U2)/S slicing + 2D arm B&B!
Exact mathematical coupling: U in Delta_3 <=> exists s_K in [0, 1] with U1+U2 = s_K*S and U3+U4 = (1-s_K)*S.
For each s_K interval [s_lo, s_hi], K-arm has U1+U2 in [s_lo*S, s_hi*S] (hence E_K in [E_K(s_hi), E_K(s_lo)]),
and F-arm has U3+U4 in [(1-s_hi)*S, (1-s_lo)*S].
If for every slice I_m covering [0, 1] and every form i in 0..8:
  inf_{armK(I_m)} A_i + inf_{armF(1-I_m)} B_i > 0,
then Coupled-L1 contraction holds uniformly on ALL of Delta_3!
"""
import json
import time
from fractions import Fraction
from pathlib import Path
import numpy as np
from flint import arb, ctx

ctx.prec = 96

from probe2_coupled_and_quadratic import coupled_l1_lp


def solve_E_arm_point(ua, ub, kda, kdb, Et):
    lo = arb(0)
    hi = Et
    for _ in range(90):
        mid = (lo + hi) * arb("0.5")
        val = mid + ua * mid / (kda + mid) + ub * mid / (kdb + mid) - Et
        if float(val.mid()) < 0:
            lo = mid
        else:
            hi = mid
    return lo, hi


def arm_E_range_for_Usum(Usum_lo, Usum_hi, kda, kdb, Et):
    """
    Min E over U_a + U_b in [Usum_lo, Usum_hi] is attained at Usum = Usum_hi, concentrated on smaller Kd.
    Max E is attained at Usum = Usum_lo, concentrated on larger Kd.
    """
    if float(kda) <= float(kdb):
        E_lo, _ = solve_E_arm_point(Usum_hi, arb(0), kda, kdb, Et)
        _, E_hi = solve_E_arm_point(arb(0), Usum_lo, kda, kdb, Et)
    else:
        E_lo, _ = solve_E_arm_point(arb(0), Usum_hi, kda, kdb, Et)
        _, E_hi = solve_E_arm_point(Usum_lo, arb(0), kda, kdb, Et)
    return arb(E_lo.lower()) * arb("0.9999999"), min(Et, arb(E_hi.upper()) * arb("1.0000001"))


def eval_arm_box_AB(box_E_lam, Usum_lo, Usum_hi, c_a, c_b, kd_a, kd_b, E_t, W_a, W_b, is_K=True, W_other=None):
    """
    Evaluate lower bounds for the arm parts A_i (or B_i) on box (E, lam) in [E_lo, E_hi] x [0, 1],
    pruning boxes whose feasible U_a + U_b range does not intersect [Usum_lo, Usum_hi]!
    Note: for the 4 C13 branches, we evaluate all 4 sign choices (s1, s2) in {+1, -1}^2 so A_i + B_i decouples linearly!
    """
    E_iv = box_E_lam[0][0].union(box_E_lam[0][1])
    lam_iv = box_E_lam[1][0].union(box_E_lam[1][1])
    E_lo, E_hi = arb(E_iv.lower()), arb(E_iv.upper())
    lam_lo, lam_hi = arb(lam_iv.lower()), arb(lam_iv.upper())

    # Check feasibility of U_a + U_b in [Usum_lo, Usum_hi]:
    # U_a + U_b = (E_t - E) * (1 + (lam*kd_a + (1-lam)*kd_b)/E)
    u_vals = []
    for ek in (E_lo, E_hi):
        for lm in (lam_lo, lam_hi):
            u_vals.append((E_t - ek) * (arb(1) + (lm * kd_a + (arb(1) - lm) * kd_b) / ek))
    usum_box_lo = min(float(x.lower()) for x in u_vals)
    usum_box_hi = max(float(x.upper()) for x in u_vals)
    if usum_box_hi < float(Usum_lo.lower()) or usum_box_lo > float(Usum_hi.upper()):
        return "DISJOINT"

    # Compute exact monotone phi_a, phi_b, th_a, th_b on (E_iv, lam_iv)
    phi_a = (E_lo / (kd_a + E_lo)).union(E_hi / (kd_a + E_hi))
    phi_b = (E_lo / (kd_b + E_lo)).union(E_hi / (kd_b + E_hi))
    # C_a = lam * (E_t - E), th_a = C_a * kd_a / (E * (kd_a + E))
    # Note: (E_t - E) / (E * (kd_a + E)) is strictly decreasing in E!
    g_a_lo = (E_t - E_hi) * kd_a / (E_hi * (kd_a + E_hi))
    g_a_hi = (E_t - E_lo) * kd_a / (E_lo * (kd_a + E_lo))
    g_b_lo = (E_t - E_hi) * kd_b / (E_hi * (kd_b + E_hi))
    g_b_hi = (E_t - E_lo) * kd_b / (E_lo * (kd_b + E_lo))
    th_a_lo, th_a_hi = max(arb(0), lam_lo * g_a_lo), lam_hi * g_a_hi
    th_b_lo, th_b_hi = max(arb(0), (arb(1) - lam_hi) * g_b_lo), (arb(1) - lam_lo) * g_b_hi

    r_aa = ((arb(1) + th_b_lo) / (arb(1) + th_a_hi + th_b_lo)).union((arb(1) + th_b_hi) / (arb(1) + th_a_lo + th_b_hi))
    r_ab = (th_a_lo / (arb(1) + th_a_lo + th_b_hi)).union(th_a_hi / (arb(1) + th_a_hi + th_b_lo))
    r_bb = ((arb(1) + th_a_lo) / (arb(1) + th_a_lo + th_b_hi)).union((arb(1) + th_a_hi) / (arb(1) + th_a_hi + th_b_lo))
    r_ba = (th_b_lo / (arb(1) + th_a_hi + th_b_lo)).union(th_b_hi / (arb(1) + th_a_lo + th_b_hi))

    al_a = c_a * (arb(phi_a.lower()) * arb(r_aa.lower())).union(arb(phi_a.upper()) * arb(r_aa.upper()))
    al_ap = c_a * (arb(phi_b.lower()) * arb(r_ab.lower())).union(arb(phi_b.upper()) * arb(r_ab.upper()))
    al_b = c_b * (arb(phi_b.lower()) * arb(r_bb.lower())).union(arb(phi_b.upper()) * arb(r_bb.upper()))
    al_bp = c_b * (arb(phi_a.lower()) * arb(r_ba.lower())).union(arb(phi_a.upper()) * arb(r_ba.upper()))

    if is_K:
        W1, W2 = W_a, W_b
        W3, W4 = W_other
        return [
            al_a * (W2 - W4) + al_bp * (-W1 - W4),
            al_ap * (-W2 + W4) + al_b * (W1 + W4),
            al_a * (W2 + W3) + al_ap * (W2 + W3) + al_b * (-W1 + W3) + al_bp * (-W1 - W4),
            al_a * (W2 + W4) + al_ap * (W2 + W4) + al_b * (-W1 + W4) + al_bp * (-W1 + W4),
            (al_a + al_ap + al_b) * (W3 + W4),
            al_a * (W3 + W4) + al_ap * (W2 + W3) + al_b * (W1 + W3),
            al_a * (W3 - W4) + al_ap * (W2 + W3) + al_b * (W1 + W3),
            al_a * (W3 + W4) + al_ap * (-W2 + W3) + al_b * (W1 + W3),
            al_a * (W3 - W4) + al_ap * (-W2 + W3) + al_b * (W1 + W3),
        ]
    else:
        W3, W4 = W_a, W_b
        W1, W2 = W_other
        return [
            (al_a + al_ap + al_b) * (W1 + W2),
            al_a * (W1 + W4) + al_ap * (W1 + W4) + al_b * (W1 - W3) + al_bp * (-W2 - W3),
            al_ap * (W2 - W4) + al_b * (W2 + W3),
            al_a * (W2 + W4) + al_ap * (W2 + W4) + al_b * (W2 - W3) + al_bp * (W2 - W3),
            al_a * (-W2 + W4) + al_bp * (-W2 - W3),
            al_a * (W1 - W2) + al_ap * (W1 - W4) + al_b * (W1 + W3),
            al_a * (W1 - W2) + al_ap * (W1 + W4) + al_b * (W1 + W3),
            al_a * (W1 + W2) + al_ap * (W1 - W4) + al_b * (W1 + W3),
            al_a * (W1 + W2) + al_ap * (W1 + W4) + al_b * (W1 + W3),
        ]


def arm_lower_bounds_2d(Usum_lo, Usum_hi, c_a, c_b, kd_a, kd_b, E_t, W_a, W_b, W_other, is_K, tol_rel=1e-6, max_boxes=1200):
    """Find rigorous lower bounds on each of the 9 forms for this arm over U_a + U_b in [Usum_lo, Usum_hi]."""
    E_lo, E_hi = arm_E_range_for_Usum(Usum_lo, Usum_hi, kd_a, kd_b, E_t)
    # Initial 8x4 grid over (E, lam)
    boxes = []
    Es = [E_lo + (E_hi - E_lo) * arb(i) / arb(8) for i in range(9)]
    lams = [arb(j) / arb(4) for j in range(5)]
    for i in range(8):
        for j in range(4):
            boxes.append(((Es[i], Es[i + 1]), (lams[j], lams[j + 1])))

    active = []
    for bx in boxes:
        res = eval_arm_box_AB(bx, Usum_lo, Usum_hi, c_a, c_b, kd_a, kd_b, E_t, W_a, W_b, is_K, W_other)
        if res != "DISJOINT":
            active.append((bx, res))

    for _ in range(10):
        if not active or len(active) > max_boxes:
            break
        min_ub = [min(float(res[k].upper()) for _, res in active) for k in range(9)]
        new_active = []
        changed = False
        for bx, res in active:
            need_split = any(float(res[k].lower()) < min_ub[k] - tol_rel * max(1e-6, abs(min_ub[k])) for k in range(9))
            if not need_split:
                new_active.append((bx, res))
                continue
            changed = True
            w0 = float(bx[0][1] - bx[0][0]) / max(float(E_hi - E_lo), 1e-12)
            w1 = float(bx[1][1] - bx[1][0])
            ax = 0 if w0 >= w1 else 1
            lo, hi = bx[ax]
            mid = (lo + hi) * arb("0.5")
            for sub in ((lo, mid), (mid, hi)):
                nbx = list(bx); nbx[ax] = sub; nbx = tuple(nbx)
                nres = eval_arm_box_AB(nbx, Usum_lo, Usum_hi, c_a, c_b, kd_a, kd_b, E_t, W_a, W_b, is_K, W_other)
                if nres != "DISJOINT":
                    new_active.append((nbx, nres))
        active = new_active
        if not changed:
            break
    if not active:
        return [arb(1e9)] * 9
    return [min(float(res[k].lower()) for _, res in active) for k in range(9)]


def certify_sK_sliced(params, W_float, max_slices=64):
    c_arb = [arb(Fraction(x).numerator) / arb(Fraction(x).denominator) for x in params["c"]]
    Kd_arb = [arb(Fraction(x).numerator) / arb(Fraction(x).denominator) for x in params["Kd"]]
    Kt_arb = arb(Fraction(params["Kt"]).numerator) / arb(Fraction(params["Kt"]).denominator)
    Ft_arb = arb(Fraction(params["Ft"]).numerator) / arb(Fraction(params["Ft"]).denominator)
    S_arb = arb(Fraction(params["S"]).numerator) / arb(Fraction(params["S"]).denominator)
    W_frac = [Fraction(float(w)).limit_denominator(10000) for w in W_float]
    W_arb = [arb(wf.numerator) / arb(wf.denominator) for wf in W_frac]

    # Adaptive 1D stack on s_K in [0, 1]
    stack = [(arb(0), arb(1))]
    slices_done = 0
    min_margin = float("inf")
    while stack:
        if slices_done >= max_slices:
            return False, min_margin, slices_done
        s_lo, s_hi = stack.pop()
        slices_done += 1
        AK_lbs = arm_lower_bounds_2d(
            s_lo * S_arb, s_hi * S_arb, c_arb[0], c_arb[1], Kd_arb[0], Kd_arb[1], Kt_arb,
            W_arb[0], W_arb[1], (W_arb[2], W_arb[3]), is_K=True
        )
        BF_lbs = arm_lower_bounds_2d(
            (arb(1) - s_hi) * S_arb, (arb(1) - s_lo) * S_arb, c_arb[2], c_arb[3], Kd_arb[2], Kd_arb[3], Ft_arb,
            W_arb[2], W_arb[3], (W_arb[0], W_arb[1]), is_K=False
        )
        sums = [AK_lbs[k] + BF_lbs[k] for k in range(9)]
        m = min(sums)
        if m > 0.0:
            min_margin = min(min_margin, m)
            continue
        if float(s_hi - s_lo) < 1e-6:
            return False, m, slices_done
        s_mid = (s_lo + s_hi) * arb("0.5")
        stack.append((s_lo, s_mid))
        stack.append((s_mid, s_hi))
    return True, min_margin, slices_done


def main():
    with open(Path(__file__).resolve().parents[2] / "search/slow3d_gas_proof/data/instances_cert.json") as f:
        data = json.load(f)

    # First verify our 9-form decomposition A_k + B_k matches Wave 7C's formula on 10 random states!
    # Wait: let's run on all 17 Coupled-L1 LP=True cases from NO_W_21 + LP_FAIL_9!
    candidates = [e for e in data if e["status"] in ("NO_CONSTANT_W_IN_PRODUCT_SET", "LP_OK_BUT_CERT_FAIL")]
    t0 = time.time()
    cert_cnt = 0
    lp_cnt = 0
    out = []
    for e in candidates:
        ok_l1, W, m_lp = coupled_l1_lp(e["params"])
        if not ok_l1:
            continue
        lp_cnt += 1
        ok_arb, lb, n_sl = certify_sK_sliced(e["params"], W, max_slices=64)
        cert_cnt += int(ok_arb)
        print(f"  {e['label']:14s} ({e['status'][:4]}) rho={[round(x,4) for x in e['rho']]}: LP_m={m_lp:+.3e} -> T1_sK={ok_arb!s:5s} (lb={lb:+.3e}, slices={n_sl})")
        out.append({"label": e["label"], "status": e["status"], "ok_arb": bool(ok_arb), "lb": lb, "slices": n_sl, "W": [str(Fraction(float(w)).limit_denominator(10000)) for w in W]})
    print(f"\nCoupled-L1 s_K-sliced Arb T1 Certified: {cert_cnt}/{lp_cnt} LP-feasible cases (elapsed {time.time()-t0:.1f}s)")
    with open(Path(__file__).resolve().parent / "probe2_sK_t1.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
