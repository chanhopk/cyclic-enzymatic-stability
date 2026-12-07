"""T2 SymPy Symbolic Verification of:
1. Radial Boundary Reduction Identity:
   dV(x* + t*r)/dt / t^2 - [(1 - t) r^T M(x*) r + t r^T M((v + x*)/2) r] == 0
   identically in 7D (2,2) and 11D (2,2,2) for arbitrary symmetric Q,
   both as an exact identity in (x*, v, t) using f_red(x) - f_red(x*)
   and directly at the exact flux-parameterized equilibrium x* where f_red(x*) == 0.
2. Dimension-Independent 12-Line No-Common-Q Proof:
   Verified identically on (2,1), (2,2), (2,2,1), (2,2,2), (3,1) in reduced coordinates:
   For enzyme E_g catalyzing consecutive steps i, i+1 with m >= 2 and Stot > E_{g,tot}:
   - u = e_{S_i} - e_{S_{i+1}} satisfies conservation laws and J_red(x) u == 0 on E_g = 0;
   - J_red(x) r_i == -sum_{g(j)=g} a_j S_j r_j - b_i r_i + c_i p_i on E_g = 0;
   - r_i + p_i == -u identically;
   forcing l(u) = u^T Q u = 0, so NO common Q > 0 exists on closure(P) or P^o.
"""
import json
import time
from pathlib import Path
import sympy as sp

OUT_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_ring_reduced(arc_lengths):
    """Build symbolic f_red(x), J_red(x), and coordinate projection P_proj / embedding L_emb."""
    m = len(arc_lengths)
    n = sum(arc_lengths)
    dim = 2 * n - 1
    a = sp.symbols(f"a1:{n+1}", positive=True)
    b = sp.symbols(f"b1:{n+1}", nonnegative=True)
    c = sp.symbols(f"c1:{n+1}", positive=True)
    Stot = sp.Symbol("Stot", positive=True)
    Etot = sp.symbols(f"Etot1:{m+1}", positive=True)
    x = list(sp.symbols(f"x1:{dim+1}", real=True))

    enz_of = []
    for j, kj in enumerate(arc_lengths):
        enz_of.extend([j] * kj)

    def unpack(state):
        S = list(state[: n - 1])
        C = list(state[n - 1 :])
        S.append(Stot - sum(S) - sum(C))
        E = []
        idx = 0
        for j, kj in enumerate(arc_lengths):
            E.append(Etot[j] - sum(C[idx : idx + kj]))
            idx += kj
        return S, C, E

    def f_red(state):
        S, C, E = unpack(state)
        dS = [sp.Integer(0)] * n
        dC = [sp.Integer(0)] * n
        for i in range(n):
            j = enz_of[i]
            bind = a[i] * S[i] * E[j] - b[i] * C[i]
            cat = c[i] * C[i]
            dS[i] -= bind
            dC[i] += bind - cat
            dS[(i + 1) % n] += cat
        return sp.Matrix(dS[: n - 1] + dC)

    fx = f_red(x)
    Jx = fx.jacobian(x)
    return {
        "arc_lengths": arc_lengths,
        "m": m,
        "n": n,
        "dim": dim,
        "enz_of": enz_of,
        "a": a,
        "b": b,
        "c": c,
        "Stot": Stot,
        "Etot": Etot,
        "x": x,
        "f_red": fx,
        "J_red": Jx,
        "unpack": unpack,
    }


def make_symbolic_Q(dim, prefix="q"):
    Q = sp.zeros(dim, dim)
    for i in range(dim):
        for j in range(i, dim):
            s = sp.Symbol(f"{prefix}_{i}_{j}", real=True)
            Q[i, j] = s
            Q[j, i] = s
    return Q


def verify_radial_boundary_reduction(arc_lengths, check_flux_eq=True):
    t0 = time.time()
    ring = build_ring_reduced(arc_lengths)
    dim = ring["dim"]
    n = ring["n"]
    m = ring["m"]
    x = ring["x"]
    fx = ring["f_red"]
    Jx = ring["J_red"]

    # Symbolic Q (symmetric), x*, v, t
    Q = make_symbolic_Q(dim)
    xs = list(sp.symbols(f"xs1:{dim+1}", real=True))
    v = list(sp.symbols(f"v1:{dim+1}", real=True))
    t = sp.Symbol("t", real=True)

    r = sp.Matrix([v[k] - xs[k] for k in range(dim)])
    xt = [xs[k] + t * r[k] for k in range(dim)]
    mid_v = [(v[k] + xs[k]) / sp.Integer(2) for k in range(dim)]

    f_xt = fx.subs(dict(zip(x, xt)))
    f_xs = fx.subs(dict(zip(x, xs)))
    J_xs = Jx.subs(dict(zip(x, xs)))
    J_mid = Jx.subs(dict(zip(x, mid_v)))

    M_xs = Q * J_xs + J_xs.T * Q
    M_mid = Q * J_mid + J_mid.T * Q

    # Since V(x) = (x - xs)^T Q (x - xs), dV/dt at x(t) = xs + t*r with f(xs)=0 is 2*t*r^T Q (f(xt) - f(xs))
    lhs_general = sp.Integer(2) * (r.T * Q * (f_xt - f_xs))[0, 0] / t
    rhs_general = ((sp.Integer(1) - t) * (r.T * M_xs * r) + t * (r.T * M_mid * r))[0, 0]
    diff_general = sp.expand(lhs_general - rhs_general)
    assert diff_general == 0, f"Radial identity failed for {arc_lengths}: {diff_general}"

    flux_eq_ok = False
    if check_flux_eq:
        # Also verify at the exact flux-parameterized equilibrium where f_red(xs) == 0 identically!
        v_flux = sp.Symbol("v_flux", positive=True)
        E_star = list(sp.symbols(f"Estar1:{m+1}", positive=True))
        a, b, c = ring["a"], ring["b"], ring["c"]
        enz_of = ring["enz_of"]
        S_star = [(b[i] + c[i]) / (a[i] * c[i]) * v_flux / E_star[enz_of[i]] for i in range(n)]
        C_star = [v_flux / c[i] for i in range(n)]
        Stot_flux = sum(S_star) + sum(C_star)
        Etot_flux = []
        idx = 0
        for j, kj in enumerate(arc_lengths):
            Etot_flux.append(E_star[j] + sum(C_star[idx : idx + kj]))
            idx += kj
        xs_flux = S_star[: n - 1] + C_star
        sub_params = {ring["Stot"]: Stot_flux}
        for j in range(m):
            sub_params[ring["Etot"][j]] = Etot_flux[j]
        sub_xs = dict(zip(xs, xs_flux))
        sub_all = {**sub_params, **sub_xs}

        f_xs_flux = sp.simplify(f_xs.subs(sub_all))
        assert all(sp.expand(e) == 0 for e in f_xs_flux), "Flux equilibrium not steady state!"

        # Now check dV(xs + t*r)/dt / t^2 WITHOUT subtracting f(xs)!
        f_xt_flux = f_xt.subs(sub_all)
        Vdot_over_t2 = sp.Integer(2) * (r.T.subs(sub_xs) * Q * f_xt_flux)[0, 0] / t
        rhs_flux = rhs_general.subs(sub_all)
        diff_flux = sp.expand(sp.together(Vdot_over_t2 - rhs_flux))
        assert diff_flux == 0, f"Flux radial identity failed for {arc_lengths}"
        flux_eq_ok = True

    elapsed = time.time() - t0
    print(f"[Radial Identity T2] {arc_lengths} (dim={dim}): general diff==0: True, flux-eq diff==0: {flux_eq_ok} ({elapsed:.2f}s)")
    return {"arc_lengths": arc_lengths, "dim": dim, "general_diff_zero": True, "flux_eq_diff_zero": flux_eq_ok, "elapsed_s": elapsed}


def verify_no_common_Q_ring(arc_lengths, enz_idx=0, step_i=0):
    """Verify the 12-line dimension-independent No-Common-Q identities in reduced coordinates:
    Suppose enzyme g=enz_idx catalyzes consecutive steps step_i and step_i+1, and m >= 2.
    In reduced coords (S_0..S_{n-2}, C_0..C_{n-1}) where S_{n-1} = Stot - sum(S_0..S_{n-2}) - sum(C):
    Projection pi_red of a full vector (dS_0..dS_{n-1}, dC_0..dC_{n-1}) is (dS_0..dS_{n-2}, dC_0..dC_{n-1}).
    Check:
      1. u = pi_red(e_{S_i} - e_{S_{i+1}}) satisfies J_red(x) u == 0 on E_g = 0.
      2. r_i = pi_red(e_{C_i} - e_{S_i}) (since E_g is determined by C's) and
         p_i = pi_red(e_{S_{i+1}} - e_{C_i}) satisfy:
           (a) r_i + p_i == -u identically,
           (b) J_red(x) r_i == -sum_{g(j)=g} a_j S_j r_j - b_i r_i + c_i p_i on E_g = 0.
      3. Witnesses x_0 and x_j in closure(P) on E_g = 0 exist for Stot > E_{g,tot} and m >= 2.
    """
    t0 = time.time()
    ring = build_ring_reduced(arc_lengths)
    m, n, dim = ring["m"], ring["n"], ring["dim"]
    enz_of = ring["enz_of"]
    assert m >= 2, "Need m >= 2 enzyme arcs"
    assert enz_of[step_i] == enz_idx and enz_of[(step_i + 1) % n] == enz_idx, "Consecutive steps must share enzyme g"

    a, b, c = ring["a"], ring["b"], ring["c"]
    x = ring["x"]
    Jx = ring["J_red"]
    Etot = ring["Etot"]
    Stot = ring["Stot"]

    def unit_S(idx):
        v = sp.zeros(dim, 1)
        if idx < n - 1:
            v[idx, 0] = 1
        return v

    def unit_C(idx):
        v = sp.zeros(dim, 1)
        v[(n - 1) + idx, 0] = 1
        return v

    # Note: in full coords, adding +1 to S_{n-1} changes nothing in reduced coords EXCEPT via conservation:
    # wait: in reduced coords (S_0..S_{n-2}, C_0..C_{n-1}), pi_red(dS, dE, dC) = (dS_0..dS_{n-2}, dC_0..dC_{n-1})
    # is an exact linear isomorphism from the stoichiometric subspace {sum dS + sum dC = 0, dE_h + sum_{g(j)=h} dC_j = 0}!
    def pi_red_S_diff(idx_plus, idx_minus):
        return unit_S(idx_plus) - unit_S(idx_minus)

    u = pi_red_S_diff(step_i, (step_i + 1) % n)
    r_vecs = [unit_C(j) - unit_S(j) for j in range(n)]
    p_vecs = [unit_S((j + 1) % n) - unit_C(j) for j in range(n)]

    # Check (2a): r_i + p_i == -u identically
    rp_sum = sp.Matrix([sp.expand(e) for e in (r_vecs[step_i] + p_vecs[step_i] + u)])
    assert all(e == 0 for e in rp_sum), f"r_i + p_i != -u: {rp_sum}"

    # Enforce E_g = 0 by substituting one C_k in arc g (say step_i) by Etot[g] - sum_{j!=step_i, g(j)=g} C_j
    arc_g_steps = [j for j in range(n) if enz_of[j] == enz_idx]
    C_sub = Etot[enz_idx] - sum(x[(n - 1) + j] for j in arc_g_steps if j != step_i)
    sub_Eg0 = {x[(n - 1) + step_i]: C_sub}
    J_Eg0 = Jx.subs(sub_Eg0)

    # Check (1): J_red(x) u == 0 on E_g = 0
    Ju = [sp.expand(e) for e in (J_Eg0 * u)]
    assert all(e == 0 for e in Ju), f"J(x) u != 0 on E_g=0: {Ju}"

    # Check (2b): J_red(x) r_i == -sum_{g(j)=g} a_j S_j r_j - b_i r_i + c_i p_i on E_g = 0
    S_exprs, _, _ = ring["unpack"](x)
    S_exprs_Eg0 = [sp.expand(s.subs(sub_Eg0)) for s in S_exprs]
    rhs_ri = -sum((a[j] * S_exprs_Eg0[j] * r_vecs[j] for j in arc_g_steps), sp.zeros(dim, 1)) - b[step_i] * r_vecs[step_i] + c[step_i] * p_vecs[step_i]
    lhs_ri = J_Eg0 * r_vecs[step_i]
    diff_ri = [sp.expand(lhs_ri[k, 0] - rhs_ri[k, 0]) for k in range(dim)]
    assert all(e == 0 for e in diff_ri), f"J(x) r_i identity failed: {diff_ri}"

    # Verify algebraic consequence for a symbolic symmetric Q:
    # Evaluate r_i^T J(x_pt)^T Q u at x_0 (S_k = Stot - Etot[g], g(k)!=g) and x_j (S_j = Stot - Etot[g] for j in arc_g),
    # and check the exact algebraic identity expressing u^T Q u as a linear combination of eq0 and eq_{step_i}!
    k_other = next(j for j in range(n) if enz_of[j] != enz_idx)
    def make_pt_on_Eg0(s_active_idx):
        S_rem = Stot - Etot[enz_idx]
        pt = [sp.Integer(0)] * dim
        if s_active_idx < n - 1:
            pt[s_active_idx] = S_rem
        pt[(n - 1) + step_i] = Etot[enz_idx]
        return dict(zip(x, pt))

    Q = make_symbolic_Q(dim)
    ell = Q * u
    eq0 = sp.expand((r_vecs[step_i].T * (Jx.subs(make_pt_on_Eg0(k_other)).T * ell))[0, 0])
    eqs_j = [sp.expand((r_vecs[step_i].T * (Jx.subs(make_pt_on_Eg0(j)).T * ell))[0, 0]) for j in arc_g_steps]
    for idx_j, j in enumerate(arc_g_steps):
        diff_eq = sp.expand(eqs_j[idx_j] - eq0)
        expected = sp.expand(-a[j] * (Stot - Etot[enz_idx]) * (r_vecs[j].T * ell)[0, 0])
        assert sp.expand(diff_eq - expected) == 0

    idx_i_in_arc = arc_g_steps.index(step_i)
    S_rem = Stot - Etot[enz_idx]
    ri_ell_from_eq = -(eqs_j[idx_i_in_arc] - eq0) / (a[step_i] * S_rem)
    pi_ell_from_eq = (eq0 + b[step_i] * ri_ell_from_eq) / c[step_i]
    uQu_direct = sp.expand((u.T * ell)[0, 0])
    uQu_from_eqs = -(ri_ell_from_eq + pi_ell_from_eq)
    assert sp.expand(sp.together(uQu_direct - uQu_from_eqs)) == 0, "u^T Q u != linear combination of eq0 and eq_i"
    elapsed = time.time() - t0
    print(f"[No-Common-Q T2] {arc_lengths} (dim={dim}, g={enz_idx}, i={step_i}): J*u=0 on E_g=0, J*r_i identity, r_i+p_i=-u all EXACT 0 ({elapsed:.2f}s)")
    return {
        "arc_lengths": arc_lengths,
        "dim": dim,
        "enz_idx": enz_idx,
        "step_i": step_i,
        "Ju_zero_on_Eg0": True,
        "Jri_identity_on_Eg0": True,
        "ri_plus_pi_eq_minus_u": True,
        "diff_eq_matches_a_j_Srem_r_j": True,
        "elapsed_s": elapsed,
    }


def main():
    t_start = time.time()
    radial_results = [
        verify_radial_boundary_reduction([2, 2], check_flux_eq=True),
        verify_radial_boundary_reduction([2, 2, 2], check_flux_eq=True),
    ]
    no_common_q_results = [
        verify_no_common_Q_ring([2, 1], enz_idx=0, step_i=0),
        verify_no_common_Q_ring([2, 2], enz_idx=0, step_i=0),
        verify_no_common_Q_ring([2, 2], enz_idx=1, step_i=2),
        verify_no_common_Q_ring([2, 2, 1], enz_idx=0, step_i=0),
        verify_no_common_Q_ring([2, 2, 2], enz_idx=0, step_i=0),
        verify_no_common_Q_ring([3, 1], enz_idx=0, step_i=0),
        verify_no_common_Q_ring([3, 1], enz_idx=0, step_i=1),
    ]
    out = {
        "tier": "T2",
        "radial_boundary_reduction_identities": radial_results,
        "no_common_Q_dimension_independent_checks": no_common_q_results,
        "total_elapsed_s": time.time() - t_start,
    }
    out_path = OUT_DIR / "radial_and_no_common_Q_T2.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path} in {time.time() - t_start:.2f}s")


if __name__ == "__main__":
    main()
