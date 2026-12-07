"""Independent Wave 12A replay. Wave scripts are not execution inputs."""

import json
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

from flint import arb, arb_mat, ctx, fmpq, fmpq_mat
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import sympy as sp

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SEARCH = PROJECT / "search"
RADIAL = SEARCH / "radial_lyapunov/data"
ARC = SEARCH / "single_arc_dissipativity/data"
SURVEY = SEARCH / "midpoint_contraction/data/survey_7d_11d.json"
GW = SEARCH / "quadrant_gas_proof/data/gw_obstruction_T2.json"
DUAL_SEEDS = RADIAL / "radial_witnesses_T0.json"
MIDPOINT = SEARCH / "midpoint_contraction/data/half_polytope_results.json"
INPUTS = [
    RADIAL / "idx40_switching_T1.json",
    RADIAL / "idx40_radial_gas_T1.json",
    RADIAL / "farkas_obstructions_T1_T2.json",
    GW,
    SURVEY,
    ARC / "t11_L1_certify.json",
    ARC / "t14_certify_entropic.json",
    ARC / "t17_L15_certify.json",
    DUAL_SEEDS,
    MIDPOINT,
]
SPECIES = ("S1", "S2", "S3", "S4", "K", "F", "C1", "C2", "C3", "C4")
GROUP = (0, 0, 1, 1)


def read(path):
    return json.loads(path.read_text())


def rational(x):
    s = str(x)
    if "." in s or "e" in s.lower():
        value = Fraction(s)
        return fmpq(value.numerator, value.denominator)
    return fmpq(s)


class Parameters(NamedTuple):
    a: tuple
    b: tuple
    c: tuple
    S: object
    E: tuple


def parameters(data):
    return Parameters(*(tuple(map(rational, data[key])) for key in ("a", "b", "c")),
                      rational(data["Stot"]), tuple(map(rational, data["Etot"])))


def ring_maps(lengths, drop):
    """Full state is substrates, free enzymes, then complexes, in cycle order."""
    group = [g for g, length in enumerate(lengths) for _ in range(length)]
    n, m = len(group), len(lengths)
    size = 2*n + m
    conservation = sp.zeros(m+1, size)
    free = [i for i in range(n) if i != drop] + list(range(n+m, size))
    lift = sp.zeros(size, 2*n-1)
    for i in range(n):
        conservation[0, i] = conservation[0, n+m+i] = 1
        conservation[1+group[i], n+m+i] = 1
    for g in range(m):
        conservation[1+g, n+g] = 1
    for j, i in enumerate(free):
        lift[i, j] = 1
        lift[drop, j] = -1
        if i >= n+m:
            lift[n+group[i-n-m], j] = -1
    unit = sp.eye(size)
    binding = [unit[:, n+m+i] - unit[:, i] - unit[:, n+group[i]] for i in range(n)]
    turnover = [unit[:, (i+1) % n] + unit[:, n+group[i]] - unit[:, n+m+i]
                for i in range(n)]
    assert conservation * lift == sp.zeros(m+1, 2*n-1)
    assert all(conservation * vector == sp.zeros(m+1, 1)
               for vector in binding + turnover)
    return group, free, lift, binding, turnover


def full_rhs(state, p):
    S, E, C = state[:4], state[4:6], state[6:]
    bind = [p.a[i]*S[i]*E[GROUP[i]] - p.b[i]*C[i] for i in range(4)]
    cat = [p.c[i]*C[i] for i in range(4)]
    return ([cat[i-1]-bind[i] for i in range(4)]
            + [sum(cat[i]-bind[i] for i in range(4) if GROUP[i] == g) for g in range(2)]
            + [bind[i]-cat[i] for i in range(4)])


def jacobian(state, p, drop=3, matrix=fmpq_mat):
    group, free, lift, binding, turnover = ring_maps((2, 2), drop)
    S, E = state[:4], state[4:6]
    entries = []
    for row in free:
        for j in range(7):
            entries.append(sum(
                int(binding[i][row]) * (
                    p.a[i]*(E[g]*int(lift[i, j]) + S[i]*int(lift[4+g, j]))
                    - p.b[i]*int(lift[6+i, j])
                ) + int(turnover[i][row])*p.c[i]*int(lift[6+i, j])
                for i, g in enumerate(group)
            ))
    return matrix(7, 7, entries)


def totals(state):
    return (
        sum(state[:4] + state[6:]),
        state[4] + state[6] + state[7],
        state[5] + state[8] + state[9],
    )


def block(matrix, n):
    return type(matrix)(n, n, [matrix[i, j] for i in range(n) for j in range(n)])


def minors(matrix):
    return [block(matrix, n).det() for n in range(1, matrix.nrows()+1)]


def arb_matrix(matrix):
    return arb_mat(matrix.nrows(), matrix.ncols(),
                   [arb(matrix[i, j]) for i in range(matrix.nrows())
                    for j in range(matrix.ncols())])


def as_arb(p):
    return Parameters(tuple(map(arb, p.a)), tuple(map(arb, p.b)), tuple(map(arb, p.c)),
                      arb(p.S), tuple(map(arb, p.E)))


def equilibrium(p, steps=500):
    """Enclose a unique root by rational signs of the scalar mass residual."""
    inverse = [1 / c for c in p.c]
    limits = [sum(inverse[i] for i in range(4) if GROUP[i] == g) for g in range(2)]

    def state(v):
        C = [v*inverse[i] for i in range(4)]
        E = [p.E[g] - v*limits[g] for g in range(2)]
        S = [(p.b[i]+p.c[i])*C[i]/(p.a[i]*E[GROUP[i]]) for i in range(4)]
        return S+E+C

    lo, hi = fmpq(0), min(p.E[g]/limits[g] for g in range(2))
    for _ in range(steps):
        mid = (lo+hi)/2
        if totals(state(mid))[0] > p.S:
            hi = mid
        else:
            lo = mid
    assert totals(state(lo))[0] <= p.S < totals(state(hi))[0]
    lo_state, hi_state = state(lo), state(hi)
    enclosure = [arb(a).union(arb(b)) for a, b in zip(lo_state, hi_state)]
    assert all(x > 0 for x in enclosure)
    assert all(value.contains(0) for value in full_rhs(enclosure, as_arb(p)))
    return enclosure, [str(arb(lo).union(arb(hi))), str(lo), str(hi)]


def exact_facets(p):
    """Exhibit relative-interior points proving each nonnegative wall is a facet."""
    assert p.S > sum(p.E)
    class_totals = (p.S, *p.E)
    results = {}
    for wall, label in enumerate(SPECIES):
        C = [p.E[g]/4 for g in GROUP]
        if wall in (4, 5):
            for i, g in enumerate(GROUP):
                if wall == 4+g:
                    C[i] = p.E[g]/2
        if wall >= 6:
            C[wall-6] = fmpq(0)
        E = [p.E[g]-sum(C[i] for i in range(4) if GROUP[i] == g) for g in range(2)]
        S = [(p.S-sum(C))/(3 if wall < 4 else 4)]*4
        if wall < 4:
            S[wall] = fmpq(0)
        x = S+E+C
        assert totals(x) == class_totals and x[wall] == 0
        assert all(x[i] > 0 for i in range(10) if i != wall)
        results[label] = list(map(str, x))
    return results


def switching(data, p):
    assert all(tuple(map(rational, data[key])) == getattr(p, key) for key in "abc")
    tau = [rational(data[key]) for key in ("tau1", "tau2")]
    class_totals = (p.S, *p.E)
    assert all(t > 0 for t in tau)
    records = []
    for repair in (False, True):
        matrices, points, residuals, eigenvalues, hurwitz_tests = [], [], [], [], []
        for k in (1, 2):
            S = list(map(rational, data[f"S{k}"]))
            E = list(map(rational, data[f"E{k}"]))
            C = [(p.E[g]-E[g])/2 for g in GROUP]
            state = S+E+C
            if repair:
                state[3] += p.S-totals(state)[0]
            assert all(value > 0 for value in state)
            residual = [x-y for x, y in zip(totals(state), class_totals)]
            assert residual[1:] == [0, 0] and (residual[0] == 0) == repair
            J = jacobian(state, p)
            # Strict Hurwitz by the exact Routh-Hurwitz criterion.
            poly = J.charpoly()
            coeffs = list(poly.coeffs())[::-1]
            H = fmpq_mat(7, 7, [coeffs[2*j-i+1] if 0 <= 2*j-i+1 <= 7 else 0
                                  for i in range(7) for j in range(7)])
            hminors = minors(H)
            assert all(x > 0 for x in hminors)
            ball = arb_matrix(J)
            eigs = ball.eig(algorithm="rump")
            assert len(eigs) == 7 and all(e.real < 0 for e in eigs)
            eigenvalues.append([str(e) for e in eigs])
            hurwitz_tests.append([float(x) for x in hminors])
            matrices.append((ball*arb(tau[k-1])).exp())
            points.append(list(map(str, state)))
            residuals.append(list(map(str, residual)))
        monodromy = matrices[1]*matrices[0]
        spectrum = monodromy.eig(algorithm="rump")
        assert len(spectrum) == 7
        assert sum(e.real < -1 for e in spectrum) == 1
        unstable = next(e for e in spectrum if e.real < -1)
        assert all(abs(e) < -unstable.real for e in spectrum if e is not unstable)
        assert all(not unstable.overlaps(e) for e in spectrum if e is not unstable)
        # A real matrix has conjugate pairs. Conjugation fixes this isolated root.
        assert unstable.imag.contains(0)
        poly = monodromy.charpoly()
        lo = rational("-1.127288")
        hi = rational("-1.127287")
        val_lo, val_hi = poly(arb(lo)), poly(arb(hi))
        assert val_lo * val_hi < 0
        tight = None
        if repair:
            left, right = map(rational, ("-1.127287859223627147463",
                                         "-1.127287859223627147462"))
            assert arb(left) < unstable.real < arb(right)
            tight = [str(left), str(right)]
        records.append({
            "exact_points_in_common_class": repair,
            "points_full_species_order": points,
            "exact_total_residuals": residuals,
            "exact_Hurwitz_minors_approx": hurwitz_tests,
            "frozen_Arb_eigenvalues": eigenvalues,
            "monodromy_Arb_eigenvalues": [str(e) for e in spectrum],
            "spectral_radius_Arb": str(-unstable.real),
            "real_root_bracket": [str(lo), str(hi)],
            "repaired_real_root_rounded_outward": tight,
            "IVT_signs": [str(val_lo), str(val_hi)],
        })
    assert records[0]["exact_total_residuals"][0] != records[0]["exact_total_residuals"][1]
    return records


def audit_radial(data, p):
    from certificate_checks import verify_controls

    Q = fmpq_mat([[rational(x) for x in row] for row in data["Q_matrix"]])
    assert Q == Q.transpose()
    q_minors = minors(Q)
    assert all(x > 0 for x in q_minors)
    assert list(map(str, q_minors)) == data["Q_leading_minors_T2"]
    xstar, flux = equilibrium(p)
    qa = arb_matrix(Q)
    possibilities = {}
    for drop in range(4):
        J = jacobian(xstar, as_arb(p), drop=drop, matrix=arb_mat)
        negM = -qa*J - J.transpose()*qa
        possibilities[SPECIES[drop]] = [str(d) for d in minors(negM)]
    J = jacobian(xstar, as_arb(p), matrix=arb_mat)
    negM_minors = minors(-qa*J - J.transpose()*qa)
    assert all(x > 0 for x in negM_minors)
    assert all(abs(float(x)-float(y)) < 5.1e-5*abs(float(x))
               for x, y in zip(negM_minors, data["negM_leading_minors_T1"]))
    facets = exact_facets(p)
    return {
        "Q_exact_Sylvester_minors": list(map(str, q_minors)),
        "equilibrium_full_species_order_Arb": list(map(str, xstar)),
        "equilibrium_flux_Arb": flux[0],
        "equilibrium_flux_exact_bracket": flux[1:],
        "minus_M_Arb_Sylvester_minors_by_eliminated_free_substrate": possibilities,
        "all_full_dimensional_boundary_facets_with_exact_relative_interior_witnesses": facets,
        "replacement_checker_controls": verify_controls(p, Q, facets),
        "input_facets": data["facets"],
        "reported_leaf_count": sum(row["n_leaves"] for row in data["facets"]),
        "replayable_leaf_count": 0,
        "missing_leaf_inputs": ["chart maps", "slab partition", "generators",
                                "basis", "Gram matrices", "multipliers",
                                "slack and residual bound specification"],
    }


def audit_farkas(data, idx37_data):
    from certificate_checks import verify_farkas

    gw = read(GW)
    S, *E = map(rational, gw["tot"])
    p = parameters(dict(gw, Stot=S, Etot=E))
    xstar = list(map(rational, gw["xs"]))
    assert all(v > 0 for v in xstar)
    assert totals(xstar) == (p.S, *p.E)
    assert full_rhs(xstar, p) == [0]*10
    named = data["wave6b_farkas_T2"]
    saved = [rational(x) for x in named["S_dual_leading_minors"]]
    assert len(saved) == 7 and all(x > 0 for x in saved)
    named37 = data["idx37_farkas_T1"]
    saved37 = [arb(x) for x in named37["S_dual_leading_minors_arb"]]
    assert len(saved37) == 7 and all(x > 0 for x in saved37)

    def rationalized(value):
        approximation = Fraction(str(value)).limit_denominator(10**6)
        return fmpq(approximation.numerator, approximation.denominator)

    p37 = Parameters(*(tuple(map(rationalized, idx37_data[key])) for key in "abc"),
                     rationalized(idx37_data["Stot"]),
                     tuple(map(rationalized, idx37_data["Etot"])))
    raw37 = read(MIDPOINT)["t1_half_polytope_switching_cert"]
    assert all(tuple(map(rational, raw37[key])) == getattr(p37, key) for key in "abc")
    seed_data = json.loads(DUAL_SEEDS.read_text(), parse_float=str)["results"]
    seeds = {row["name"]: row for row in seed_data}
    x37, flux37 = equilibrium(p37)

    def reconstruct(params, xeq, record, expected, use_arb):
        # Restore every numerically active face in the two enzyme pools and
        # the remaining free substrate pool, with exact conservation.
        tolerance = fmpq(1, 10**8)
        chart = (0, 1, 2, 6, 7, 8, 9)

        def repair_pool(values, expected_total):
            assert min(values) > -tolerance
            clipped = [fmpq(0) if abs(x) < tolerance else x for x in values]
            return [expected_total*x/sum(clipped) for x in clipped]

        equilibrium_cuts = [{"weight": weight, "direction": direction}
                            for weight, direction in record["m_cuts"]]
        boundary_cuts = []
        maximum_change = fmpq(0)
        zero_species = []
        for weight, seven in record["b_cuts"]:
            s1, s2, s3, c1, c2, c3, c4 = map(rational, seven)
            K, F = params.E
            input_c = [c1, c2, c3, c4]
            C = []
            E_free = []
            for subs, total in ((input_c[:2], K), (input_c[2:], F)):
                ca, cb, free = repair_pool(subs+[total-sum(subs)], total)
                C.extend([ca, cb])
                E_free.append(free)
            S = repair_pool([s1, s2, s3, params.S-s1-s2-s3-sum(input_c)],
                            params.S-sum(C))
            point = S+E_free+C
            zero_species.append([name for name, x in zip(SPECIES, point) if x == 0])
            assert zero_species[-1]
            boundary_cuts.append({"weight": weight, "point": list(map(str, point))})
            maximum_change = max(maximum_change, *(abs(point[i]-rational(v))
                                                   for i, v in zip(chart, seven)))
        assert maximum_change < tolerance
        assert (len(equilibrium_cuts), len(boundary_cuts)) == (
            expected["n_m_cuts"], expected["n_b_cuts"])
        payload = {"equilibrium_cuts": equilibrium_cuts, "boundary_cuts": boundary_cuts}
        dual_minors = verify_farkas(params, xeq, payload, use_arb=use_arb)
        return {
            "parameters": {k: list(map(str, getattr(params, k))) for k in "abc"} | {
                "Stot": str(params.S), "Etot": list(map(str, params.E))},
            "cut_chart": [SPECIES[i] for i in chart],
            "maximum_repair_exact": str(maximum_change),
            "maximum_repair_approx": float(maximum_change),
            "boundary_zero_species": zero_species,
            "dual_minors": list(map(str, dual_minors)),
            "dual_minors_approx": list(map(float, dual_minors)),
            "payload": payload,
        }

    gw_result = reconstruct(p, xstar, seeds["Wave6B_Gw_obstruction"], named,
                            use_arb=False)
    result37 = reconstruct(p37, x37, seeds["7D_half_polytope_Pstar_idx37_rat"],
                           named37, use_arb=True)
    return {
        "wave6B_equilibrium_exact": gw["xs"],
        "wave6B_totals_exact": gw["tot"],
        "reported_wave6B_minors_approx": [float(x) for x in saved],
        "reported_idx37_minors": list(map(str, saved37)),
        "reconstructed_exact_Wave6B": gw_result,
        "reconstructed_Arb_idx37": result37,
        "rationalized_idx37_equilibrium_flux_Arb": flux37[0],
        "verified_replacement_boundary_cuts": sum((named["n_b_cuts"], named37["n_b_cuts"])),
        "missing_from_official_summary": ["the precise rationalization rule",
                                          "the original full-precision cuts and weights"],
    }


def symbolic():
    # General quadratic vector field: the A and B contractions represent
    # arbitrary dimension after pairing with r^T Q. B is the Hessian term.
    t, A, B = sp.symbols("t A B")
    assert sp.expand(2*(t*A+t*t*B/2)/t - ((1-t)*2*A+t*(2*A+B))) == 0

    layouts = [(2, 1), (2, 2), (2, 2, 1), (2, 2, 2), (3, 1)]
    no_common = []
    for lengths in layouts:
        n, m = sum(lengths), len(lengths)
        drop = n-1
        group, free, _, binding, turnover = ring_maps(lengths, drop)
        dx = 2*n+m
        x = sp.symbols(f"x:{dx}")
        a, b, c = (sp.symbols(f"{symbol}:{n}") for symbol in "abc")
        full = sum((binding[i]*(a[i]*x[i]*x[n+g]-b[i]*x[n+m+i])
                    + turnover[i]*c[i]*x[n+m+i]
                    for i, g in enumerate(group)), sp.zeros(dx, 1))
        J = full.jacobian(x)
        for i in range(n-1):
            if group[i] != group[i+1]:
                continue
            g = group[i]
            unit = sp.eye(dx)
            u = unit[:, i]-unit[:, i+1]
            face = J.subs(x[n+g], 0)
            assert face*u == sp.zeros(dx, 1)
            assert binding[i]+turnover[i] == -u
            expected = -sum((a[j]*x[j]*binding[j]
                             for j in range(n) if group[j] == g), sp.zeros(dx, 1))
            expected += -b[i]*binding[i]+c[i]*turnover[i]
            assert (face*binding[i]-expected).applyfunc(sp.expand) == sp.zeros(dx, 1)
            k = next(j for j in range(n) if group[j] != g)
            remainder = sp.symbols("R")
            zerofree = dict.fromkeys(x[:n], 0)
            f0 = expected.subs(zerofree | {x[k]: remainder})
            fi = expected.subs(zerofree | {x[i]: remainder})
            assert (fi-f0+remainder*a[i]*binding[i]).applyfunc(sp.expand) == sp.zeros(dx, 1)
            no_common.append([list(lengths), i+1, k+1])

    U, c, vstar, E, K, Et, q = sp.symbols("U c vstar E K Et q", positive=True)
    q_of_E = (Et-E)*(K+E)/E
    h = E/(K+E)
    # Explicit primitive of log(h(q)); check directly in E coordinates.
    primitive = q_of_E*sp.log(h)+K*Et/E+K*sp.log(E)
    assert sp.simplify(sp.diff(primitive, E)/sp.diff(q_of_E, E)-sp.log(h)) == 0
    assert sp.expand_log(sp.diff(U*(sp.log(c*U/vstar)-1), U)
                         +sp.log(h)-sp.log(c*U*h/vstar), force=True).expand() == 0
    D1 = 1+q*K/(K+E)**2
    r = q*K/(K+E)**2
    dE_dq = -h/D1
    assert sp.simplify(-q*sp.diff(sp.log(h), E)*dE_dq-r/(1+r)) == 0

    s, z = sp.symbols("s z", positive=True)
    phi = lambda v: v*sp.log(v/vstar)-v+vstar
    div = s*sp.log(s/z)-s+z
    assert sp.expand_log((phi(s)-phi(z)-div-(s-z)*sp.log(z/vstar)).expand(),
                         force=True).expand() == 0

    U1, U2, K1, K2 = sp.symbols("U1 U2 K1 K2", positive=True)
    constraint = E+U1*E/(K1+E)+U2*E/(K2+E)-Et
    D = sp.diff(constraint, E)
    cross_12 = sp.diff(sp.log(E/(K1+E)), E)*(-sp.diff(constraint, U2)/D)
    cross_21 = sp.diff(sp.log(E/(K2+E)), E)*(-sp.diff(constraint, U1)/D)
    assert sp.cancel(cross_12-cross_21+(K1-K2)/(D*(K1+E)*(K2+E))) == 0

    # Trace check using independent generic nonsymmetric entries of J.
    size = 3
    Q = sp.Matrix(size, size, lambda i, j: sp.Symbol(f"Q{min(i,j)}{max(i,j)}"))
    J = sp.Matrix(size, size, sp.symbols("J:9"))
    R = sp.Matrix(sp.symbols("R:3"))
    F = sp.Matrix(sp.symbols("F:3"))
    for velocity, pairing in ((J*R, (R.T*(Q*J+J.T*Q)*R)[0]),
                              (F, 2*(R.T*Q*F)[0])):
        assert sp.expand(sp.trace(Q*(R*velocity.T+velocity*R.T))-pairing) == 0
    return {"radial": "zero", "no_common_ring_cases": no_common,
            "entropy_primitive_gradient_KL_curvature_curl": "zero",
            "dual_trace_coefficients": "zero"}


def arc_simulation(idx37_data):
    a, b, c, Et = (np.array(idx37_data[key][:2]) for key in ("a", "b", "c", "Etot"))
    Et = Et[0]
    K = b/a
    entropy = read(ARC/"t14_certify_entropic.json")
    l1 = read(ARC/"t11_L1_certify.json")["idx37_arc1|2"]
    l15 = read(ARC/"t17_L15_certify.json")
    v = entropy["2"]["v_star"]
    Cs = v/c
    Es = Et-sum(Cs)
    assert Es > 0

    def free_enzyme(state):
        return brentq(lambda e: e+state @ (e/(K+e))-Et, 0, Et,
                       xtol=1e-16, rtol=9e-16)

    def flux(state, dim):
        if dim == 2:
            E = free_enzyme(state)
            return c*state*(E/(K+E))
        return c*state[2:4]

    def solve(dim, supply, amplitude, width, tail):
        if dim == 2:
            start = Cs*(K+Es)/Es
        else:
            start = np.r_[(b+c)*Cs/(a*Es), Cs]

        def density(y):
            z = (y-v)/v
            if supply == "ent":
                # Stable evaluation near equilibrium avoids subtracting 1+z from 1.
                if abs(z) < 1e-4:
                    return v*z*z*(0.5+z*(-1/6+z*(1/12+z*(-1/20+z/30))))
                return v*((1+z)*np.log1p(z)-z)
            return abs(y-v)**supply

        def dynamics(t, x, u):
            v1, v2 = flux(x[:dim], dim)
            if dim == 2:
                return np.r_[u-v1, v1-v2, density(v2)]
            S, C = x[:2], x[2:4]
            net = a*S*(Et-sum(C))-b*C
            return np.r_[[u, v1]-net, net-[v1, v2], density(v2)]

        def sensitivity(t, x, u):
            if dim == 2:
                U = x[:2]
                E = free_enzyme(U)
                h = E/(K+E)
                dh = K/(K+E)**2
                grad_v = np.diag(c*h)-np.outer(c*U*dh, h)/(1+U@dh)
                field = np.array([-grad_v[0], grad_v[0]-grad_v[1]])
            else:
                S, C = x[:2], x[2:4]
                E = Et-sum(C)
                grad_net = np.c_[np.diag(a*E), -np.outer(a*S, np.ones(2))-np.diag(b)]
                grad_v = np.c_[np.zeros((2, 2)), np.diag(c)]
                field = np.vstack((-grad_net[0], grad_v[0]-grad_net[1], grad_net-grad_v))
            y = flux(x[:dim], dim)[-1]
            density_derivative = (np.log(y/v) if supply == "ent" else
                                  supply*np.sign(y-v)*abs(y-v)**(supply-1))
            return np.c_[np.vstack((field, density_derivative*grad_v[-1])),
                         np.zeros(dim+1)]

        start = np.r_[start, 0.]
        assert np.max(np.abs(dynamics(0, start, v))) < 1e-12
        x = start
        for duration, u in [(width, amplitude*v), (tail, v)]:
            solution = solve_ivp(dynamics, (0, duration), x, method="Radau",
                                 args=(u,), jac=sensitivity, rtol=1e-12, atol=1e-15)
            assert solution.success
            assert np.min(solution.y[:dim]) > 0
            if dim == 4:
                assert np.min(Et-solution.y[2]-solution.y[3]) > 0
            x = solution.y[:, -1]
        cost_in = width*density(amplitude*v)
        return {"int_u": cost_in, "int_y": x[-1], "ratio": x[-1]/cost_in,
                "terminal_displacement_inf": np.max(np.abs(x[:dim]-start[:dim])),
                "terminal_output": flux(x[:dim], dim)[-1]}

    results = {}
    for dim in (2, 4):
        e = entropy[str(dim)]
        results[f"ent_{dim}D"] = solve(dim, "ent", e["alpha"], e["T"], e["Ttail"])
        assert abs(results[f"ent_{dim}D"]["ratio"]-e["Radau"]["ent"]["ratio"]) < 1e-7
        lp = l15[str(dim)]
        results[f"L1.5_{dim}D"] = solve(dim, 1.5, 1+lp["alpha"], lp["d"], lp["tail"])
        assert abs(results[f"L1.5_{dim}D"]["ratio"]-lp["Radau"]["L1.5"]) < 1e-7
    results["L1_2D"] = solve(2, 1, 1+l1["alpha"], l1["pulse_width"], l1["tail"])
    assert abs(results["L1_2D"]["ratio"]-l1["Radau"]["ratio"]) < 1e-7
    return {"v_star": v, "Kd": K.tolist(), "E_total": Et, "results": results}


def main():
    ctx.dps = 120
    switch_data, gas_data, dual_data = map(read, INPUTS[:3])
    idx37 = read(SURVEY)["suite_b"][37]
    assert idx37["idx"] == 37
    p = parameters(gas_data)
    output = {
        "species_order": SPECIES,
        "symbolic": symbolic(),
        "switching_original_and_exact_repair": switching(switch_data, p),
        "radial_GAS_partial_checks": audit_radial(gas_data, p),
        "Farkas_partial_checks": audit_farkas(dual_data, idx37),
        "arc_Radau_T0": arc_simulation(idx37),
    }
    (HERE/"replay_results.json").write_text(json.dumps(output, indent=2)+"\n")
    print("Independent algebra, dynamics and available-data checks completed.")
    for title, result in output["arc_Radau_T0"]["results"].items():
        print(title, result["ratio"])
    for mode in output["switching_original_and_exact_repair"]:
        print("Exact common class:", mode["exact_points_in_common_class"],
              "Arb spectral radius:", mode["spectral_radius_Arb"])


if __name__ == "__main__":
    main()
