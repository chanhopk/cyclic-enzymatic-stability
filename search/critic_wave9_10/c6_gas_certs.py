"""Critic Wave 11A, target 3: exact rational GAS certificates for 2+2 (own enumeration, own Jacobian, own Q for the SubRich half-polytope case),
plus audit of the stored P for the two Case-B certificates, plus numeric stress of the analytic Markov-metric theorem."""
import sys, json, time, itertools
from fractions import Fraction
from pathlib import Path
import numpy as np
import sympy as sp
import flint
from scipy.optimize import linprog
from scipy.integrate import solve_ivp
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from ringlib import Ring, arcs_to_g, equilibrium_from_flux, to_fmpq
import c5_midpoint_polytope as c5

F = Fraction
OUT = {}
R = Ring(arcs_to_g((2, 2)))
DATA = str(PROJECT / 'search/midpoint_contraction/data') + '/'


def leading_minors_pos(M):
    """exact: all leading principal minors > 0 for a Fraction matrix (symmetrised check)."""
    n = len(M)
    sym = all(M[i][j] == M[j][i] for i in range(n) for j in range(n))
    Q = to_fmpq(M)
    minors = []
    for k in range(1, n + 1):
        sub = flint.fmpq_mat(k, k, [Q[i, j] for i in range(k) for j in range(k)])
        minors.append(sub.det())
    ok = all(m > 0 for m in minors)
    return sym, ok, [float(m) for m in minors]


def neg_lyap(Q, J):
    n = len(Q)
    return [[-(sum(Q[i][k] * J[k][j] + J[k][i] * Q[k][j] for k in range(n))) for j in range(n)] for i in range(n)]


def vertices_shifted(Stot, Etot, Emin=None):
    Emin = Emin or [F(0), F(0)]
    Eeff = [Etot[j] - Emin[j] for j in range(2)]
    vs = c5.enumerate_vertices(R, Stot, Eeff)
    out = []
    for v in vs:
        v = list(v)
        for j in range(2):
            v[R.iE(j)] += Emin[j]
        out.append(v)
    return out


def audit_stored_P(name):
    d = json.load(open(DATA + 'certified_T1_T2_results.json'))
    rec = [r for r in d['t2_gas_certificates'] if r['name'] == name][0]
    a = [F(s) for s in rec['a']]; b = [F(s) for s in rec['b']]; c = [F(s) for s in rec['c']]
    Stot = F(rec['Stot']); Etot = [F(s) for s in rec['Etot']]; Emin = [F(s) for s in rec['Emin']]
    P = [[F(s) for s in row] for row in rec['P_matrix']]
    vs = vertices_shifted(Stot, Etot, Emin)
    sym, okP, minP = leading_minors_pos(P)
    allok = True; worst = []
    for v in vs:
        J = R.Jred(v, a, b, c)
        M = neg_lyap(P, J)
        s_, ok, mn = leading_minors_pos(M)
        allok &= (s_ and ok)
        worst.append(min(mn))
    # vertex states strictly feasible? (E>=Emin, min E among vertices)
    Emins = [min(v[R.iE(j)] for v in vs) for j in range(2)]
    # claimed vs. own minors of P
    stored = [F(s) for s in rec['P_leading_minors']]
    to_Q = to_fmpq(P)
    own = []
    for k in range(1, 8):
        sub = flint.fmpq_mat(k, k, [to_Q[i, j] for i in range(k) for j in range(k)])
        own.append(F(int(sub.det().p), int(sub.det().q)))
    return dict(name=name, n_vertices=len(vs), P_symmetric=sym, P_posdef_exact=okP, all_vertex_LMI_negdef_exact=bool(allok),
                min_vertex_minor_float=min(worst), stored_minors_match_mine=bool(own == stored), min_E_over_vertices=[str(e) for e in Emins],
                Stot=str(Stot), Etot=[str(e) for e in Etot], a=rec['a'], b=rec['b'], c=rec['c'])


# ---------------------------------------------------------------- own Q for the half-polytope certificate
def find_Q(Js, iters=400, seed=0, bound=1.0):
    n = Js[0].shape[0]
    idx = [(i, j) for i in range(n) for j in range(i, n)]
    npar = len(idx)

    def Qof(th):
        Q = np.zeros((n, n))
        for t, (i, j) in enumerate(idx):
            Q[i, j] = th[t]; Q[j, i] = th[t]
        return Q

    def cut_row(vv, J=None):
        # coefficient vector of v^T (Q J + J^T Q) v wrt Q entries, or v^T Q v when J None
        row = np.zeros(npar)
        for t, (i, j) in enumerate(idx):
            if J is None:
                row[t] = vv[i] * vv[j] * (1 if i == j else 2)
            else:
                # d/dQ_ij of 2 v^T Q J v = 2 sum_ij Q_ij v_i (Jv)_j  (Q symmetric -> entries i,j and j,i)
                Jv = J @ vv
                val = vv[i] * Jv[j] + (vv[j] * Jv[i] if i != j else 0.0)
                row[t] = 2 * val
        return row
    A_ub, b_ub = [], []
    rng = np.random.default_rng(seed)
    # initial cuts: random directions
    for J in Js:
        for _ in range(3):
            vv = rng.normal(size=n); vv /= np.linalg.norm(vv)
            r = cut_row(vv, J)
            A_ub.append(np.append(r, 1.0)); b_ub.append(0.0)           # v^T M v + t <= 0
    for _ in range(10):
        vv = rng.normal(size=n); vv /= np.linalg.norm(vv)
        A_ub.append(np.append(-cut_row(vv), 1.0)); b_ub.append(0.0)    # -v^T Q v + t <= 0   (Q >= t I)
    best = None
    for it in range(iters):
        c_obj = np.zeros(npar + 1); c_obj[-1] = -1.0
        res = linprog(c_obj, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=[(-bound, bound)] * npar + [(0, 1)], method='highs')
        th = res.x[:-1]; t = res.x[-1]
        Q = Qof(th)
        # evaluate true margin
        eq = np.linalg.eigvalsh(Q)
        mq = eq[0]
        worst = -1e18; wcut = []
        for J in Js:
            M = Q @ J + J.T @ Q
            w, V = np.linalg.eigh(M)
            worst = max(worst, w[-1])
            if w[-1] > -0.5 * t:
                A_ub.append(np.append(cut_row(V[:, -1], J), 1.0)); b_ub.append(0.0)
        if mq < 0.5 * t:
            V = np.linalg.eigh(Q)[1]
            A_ub.append(np.append(-cut_row(V[:, 0]), 1.0)); b_ub.append(0.0)
        margin = min(mq, -worst)
        if best is None or margin > best[0]:
            best = (margin, Q.copy(), t)
        if worst < -0.5 * t and mq > 0.5 * t and t > 1e-9:
            break
    return best


def halfpoly_subrich():
    a = [F(1)] * 4; b = [F(1)] * 4; c = [F(2), F(1), F(3), F(1)]
    xs = equilibrium_from_flux(R, a, b, c, F(1), [F(1), F(1)])
    tot = R.totals(xs)
    info = dict(x_star=[str(z) for z in xs], f_at_xstar_zero=all(z == 0 for z in R.f(xs, a, b, c)), totals=[str(z) for z in tot],
                totals_match_stored=(tot == [F(29, 3), F(5, 2), F(7, 3)]))
    stored = json.load(open(DATA + 'half_polytope_results.json'))['t2_subrich_half_polytope_cert']
    info['stored_Stot'] = stored['Stot']; info['stored_Etot'] = stored['Etot']
    Stot, Etot = tot[0], tot[1:]
    verts = vertices_shifted(Stot, Etot)
    info['n_vertices_P'] = len(verts)
    ws = [[(vk + xk) / 2 for vk, xk in zip(v, xs)] for v in verts]
    info['all_w_strictly_positive'] = all(all(z > 0 for z in w_) for w_ in ws)
    info['min_w_entry'] = str(min(min(w_) for w_ in ws))
    Jex = [R.Jred(w_, a, b, c) for w_ in ws]
    Jf = [np.array([[float(e) for e in row] for row in J]) for J in Jex]
    # every vertex Jacobian strictly Hurwitz?
    info['max_Re_eig_vertex_J'] = max(float(np.max(np.linalg.eigvals(J).real)) for J in Jf)
    # Lyapunov candidate attempts
    J0 = np.mean(Jf, axis=0)
    from scipy.linalg import solve_continuous_lyapunov
    Q0 = solve_continuous_lyapunov(J0.T, -np.eye(7)); Q0 = 0.5 * (Q0 + Q0.T)
    m0 = max(np.max(np.linalg.eigvalsh(Q0 @ J + J.T @ Q0)) for J in Jf)
    info['mean_Lyapunov_Q_worst_eig'] = float(m0)
    best = find_Q(Jf, iters=300)
    info['cutting_plane_margin'] = float(best[0]); info['cutting_plane_t'] = float(best[2])
    Q = best[1]
    ok = False
    for den in [10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 8, 10 ** 10]:
        Qq = [[F(float(Q[i, j])).limit_denominator(den) for j in range(7)] for i in range(7)]
        Qq = [[Qq[min(i, j)][max(i, j)] for j in range(7)] for i in range(7)]
        symQ, okQ, minQ = leading_minors_pos(Qq)
        if not okQ:
            continue
        allv = True; mins = []
        for J in Jex:
            s_, ok_, mn = leading_minors_pos(neg_lyap(Qq, J))
            allv &= (s_ and ok_); mins.append(min(mn))
        if allv:
            ok = True; info['rational_denominator_used'] = den; break
    info['Q_exact_posdef'] = bool(ok and okQ)
    info['all_36_vertex_LMIs_negdef_exact'] = bool(ok)
    if ok:
        info['Q'] = [[str(e) for e in row] for row in Qq]
        info['Q_minors_float'] = minQ
        info['min_vertex_minor_float'] = min(mins)
        # nonlinear sanity: ODE from random initial states in P, V(x)=(x-x*)^T Q (x-x*) monotone decreasing?
        info['ode_check'] = ode_check(a, b, c, Stot, Etot, xs, Qq, R)
    return info


def ode_check(a, b, c, Stot, Etot, xs, Qq, R):
    Qf = np.array([[float(e) for e in row] for row in Qq])
    af = [float(z) for z in a]; bf = [float(z) for z in b]; cf = [float(z) for z in c]
    ystar = np.array([float(xs[i]) for i in R.yidx()])
    St = float(Stot); Et = [float(e) for e in Etot]
    rng = np.random.default_rng(5)
    viol = 0; worst_ratio = 0; tested = 0
    for trial in range(12):
        # random vertex-ish start
        w = rng.dirichlet(np.ones(10) * 0.3)
        # build a feasible state: Cs from enzyme budgets, S from the rest
        C = np.zeros(4)
        C[:2] = rng.dirichlet(np.ones(3) * 0.4)[:2] * Et[0]; C[2:] = rng.dirichlet(np.ones(3) * 0.4)[:2] * Et[1]
        S = rng.dirichlet(np.ones(4) * 0.3) * (St - C.sum())
        y0 = np.array([S[0], S[1], S[2], C[0], C[1], C[2], C[3]])

        def rhs(t, y):
            x = [0.0] * R.nsp
            Sx = [y[0], y[1], y[2], St - y[:7].sum()]
            for i in range(4):
                x[R.iS(i)] = Sx[i]; x[R.iC(i)] = y[3 + i]
            x[R.iE(0)] = Et[0] - y[3] - y[4]; x[R.iE(1)] = Et[1] - y[5] - y[6]
            fx = R.f(x, af, bf, cf)
            return [fx[i] for i in R.yidx()]
        sol = solve_ivp(rhs, [0, 60], y0, method='Radau', rtol=1e-11, atol=1e-13, dense_output=True)
        ts = np.linspace(0, 60, 400)
        Vs = []
        for t in ts:
            z = sol.sol(t) - ystar
            Vs.append(float(z @ Qf @ z))
        Vs = np.array(Vs)
        tested += 1
        viol += int(np.any(np.diff(Vs) > 1e-12 * max(Vs[0], 1)))
    return dict(trajectories=tested, monotone_violations=int(viol))


# ------------------------------------------------------------------ analytic theorem stress test
def markov_stress(ntrials=200, seed=0):
    rng = np.random.default_rng(seed)
    g = [0, 0, 1, 1]
    worst_gap = -1e9; worstV = -1e9; tested = 0; lam_vals = []
    for _ in range(ntrials * 20):
        c = np.exp(rng.uniform(-2, 2, 4)); a = np.exp(rng.uniform(-3, 3, 4)); b = np.exp(rng.uniform(-3, 3, 4)) * (rng.random(4) < 0.8)
        Et = np.exp(rng.uniform(-1, 3, 2)); Et_of = np.array([Et[g[i]] for i in range(4)])
        Stot = rng.uniform(0.01, 1) * float(np.min(Et)) * np.exp(rng.uniform(-3, 0))
        piS = (b + c) / (a * Et_of * c); piC = 1 / c
        sumInvc = np.array([sum(1 / c[l] for l in range(4) if g[l] == g[i]) for i in range(4)])
        X = (b + c) / (Et_of * c) + a * sumInvc
        Lam = 2 * np.sqrt(2) * Stot * np.sqrt(np.sum(X ** 2))
        if Lam >= 1:
            continue
        Pi = np.sum(piS) + np.sum(piC)
        lam_vals.append(Lam)
        for _ in range(10):
            # random states x,y in P
            def rstate():
                C = np.zeros(4)
                C[:2] = rng.dirichlet(np.ones(3) * 0.5)[:2] * Stot * rng.uniform(0, 1) * 0.5
                C[2:] = rng.dirichlet(np.ones(3) * 0.5)[:2] * Stot * rng.uniform(0, 1) * 0.5
                if C.sum() > Stot:
                    C *= Stot / C.sum() * rng.uniform(0, 1)
                S = rng.dirichlet(np.ones(4) * 0.5) * (Stot - C.sum())
                return S, C
            Sx, Cx = rstate(); Sy, Cy = rstate()
            def E_of(C):
                return np.array([Et[0] - C[0] - C[1], Et[1] - C[2] - C[3]])
            Ex, Ey = E_of(Cx), E_of(Cy)
            def rhs(S, C, E):
                bind = a * S * E[g] - b * C
                dS = -bind + c[(np.arange(4) - 1) % 4] * C[(np.arange(4) - 1) % 4]
                dC = bind - c * C
                return dS, dC
            dSx, dCx = rhs(Sx, Cx, Ex); dSy, dCy = rhs(Sy, Cy, Ey)
            dS = Sx - Sy; dC = Cx - Cy
            u = dS / piS; v = dC / piC
            Vdot = float(np.sum(u * (dSx - dSy)) + np.sum(v * (dCx - dCy)))
            D0 = float(np.sum((1 + 2 * b / c) * (u - v) ** 2 + (v - np.roll(u, -1)) ** 2))
            V = 0.5 * float(np.sum(dS ** 2 / piS) + np.sum(dC ** 2 / piC))
            tested += 1
            # claimed: Vdot <= -(1-Lam)/2 * D0 ; V <= Pi * D0
            worst_gap = max(worst_gap, Vdot + (1 - Lam) / 2 * D0 if D0 > 0 else -1)
            worstV = max(worstV, (V - Pi * D0) if D0 > 0 else -1)
        if len(lam_vals) >= ntrials:
            break
    return dict(tested_pairs=tested, n_param_sets=len(lam_vals), max_Lambda=float(max(lam_vals)), min_Lambda=float(min(lam_vals)),
             max_violation_Vdot_bound=float(worst_gap), max_violation_V_le_Pi_D0=float(worstV))


def poincare_constant_check(nsamp=200000, seed=2):
    """sup |w_p| / sqrt(sum_edges Delta^2) over pi-zero-mean w on 8-cycle (any positive pi) <= sqrt(2) (claimed). Adversarial: put pi mass at one node."""
    rng = np.random.default_rng(seed)
    best = 0.0
    for _ in range(nsamp // 100):
        pi = np.exp(rng.uniform(-8, 8, 8))
        w = rng.normal(size=(100, 8))
        w -= (w @ pi / pi.sum())[:, None]
        D = np.sum((w - np.roll(w, -1, axis=1)) ** 2, axis=1)
        best = max(best, float(np.max(np.max(np.abs(w), axis=1) / np.sqrt(D))))
    # extremal: w = indicator of the node far from mass concentration
    pi = np.ones(8) * 1e-9; pi[0] = 1.0
    w = np.zeros(8); w[4] = 1.0; w -= (w @ pi) / pi.sum()
    D = np.sum((w - np.roll(w, -1)) ** 2)
    best = max(best, float(np.max(np.abs(w)) / np.sqrt(D)))
    # linear ramp on the cycle to maximise: w_p = distance-like (tent) -> |w|max / sqrt(D)
    return best


if __name__ == '__main__':
    t0 = time.time()
    OUT['stored_P_audits'] = []
    for nm in ['gw_obstruct_CaseB_Stot36', 'ordered_22_CaseB_b0', 'ordered_22_SubRich_absorbing_Kabs']:
        r_ = audit_stored_P(nm); OUT['stored_P_audits'].append(r_)
        print({k: v for k, v in r_.items() if k not in ('a', 'b', 'c')}, flush=True)
    OUT['halfpoly_subrich'] = halfpoly_subrich(); print({k: v for k, v in OUT['halfpoly_subrich'].items() if k != 'Q'}, flush=True)
    OUT['markov_stress'] = markov_stress(); print(OUT['markov_stress'], flush=True)
    OUT['poincare_sup_ratio'] = poincare_constant_check(); print('poincare', OUT['poincare_sup_ratio'], 'sqrt2=', np.sqrt(2), flush=True)
    OUT['elapsed_s'] = round(time.time() - t0, 1)
    json.dump(OUT, open(HERE / 'data/c6_gas_certs.json', 'w'), indent=1, default=str)
