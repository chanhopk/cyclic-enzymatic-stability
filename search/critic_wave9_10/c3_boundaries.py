"""Critic Wave 11A, target 1c: sharp boundaries.  (A) k=2 passivity middle-coefficient discriminant argument,
(B) exact rational Routh for (3,2),(3,3),A-B-A-B witnesses, (C) own homotopy for complex Hopf pairs in ordered (3,2),(3,3) with Arb enclosures,
(D) slow-limit (2,2,2) witnesses (given (8/25,1000,1000) params; own optimisation for (1/2,2,2))."""
import sys, json, time
from fractions import Fraction
from pathlib import Path
import numpy as np
import sympy as sp
import mpmath as mp
import flint
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from ringlib import Ring, arcs_to_g, equilibrium_from_flux, charpoly_fmpq, routh_first_col, sign_changes, to_fmpq
import c2_arcs_and_slow as c2

F = Fraction
OUT = {}
lam = sp.Symbol('lam')
w = c2.w


def A_k2_discriminant():
    L2, N2, (r, q, b, c) = c2.arc_LN(2)
    dl = sp.Symbol('dl', nonnegative=True)
    L2s = sp.expand(L2.subs(c[0], c[1] + dl)); N2s = sp.expand(N2.subs(c[0], c[1] + dl))
    d = sp.expand(c2.passivity(L2s, N2s) / w ** 2)
    W = sp.Symbol('W', positive=True)
    Pw = sp.Poly(sp.expand(d.subs(w, sp.sqrt(W))), W)
    cf = {int(m_[0]): cc for m_, cc in zip(Pw.monoms(), Pw.coeffs())}
    C0, C1, C2, C3 = cf[0], cf[1], cf[2], cf[3]
    gens = (*r, *q, *b, c[1], dl)
    Pc1 = sp.Poly(C1, *gens)
    C1neg = sum(-co * sp.prod([g_ ** e for g_, e in zip(gens, mon)]) for mon, co in zip(Pc1.monoms(), Pc1.coeffs()) if co < 0)
    disc = sp.expand(4 * C2 * C0 - C1neg ** 2)
    res = dict(C3=str(C3), C2=c2.monomial_signs(C2, gens), C0=c2.monomial_signs(C0, gens), C1=c2.monomial_signs(C1, gens),
               C1neg_terms=len(Pc1.coeffs()) and sum(1 for co in Pc1.coeffs() if co < 0),
               disc_4C2C0_minus_C1neg_sq=c2.monomial_signs(disc, gens))
    # the middle-coefficient argument also needs C2 W^2 + C1 W + C0 > 0 for all W>0: if C1>=0 trivial; else C1^2 <= C1neg^2 < 4 C2 C0.
    return res


# ---------------------------------------------------------------- exact Routh witnesses
def routh_report(R, x, a, b, c):
    J = R.Jred(x, a, b, c)
    cp = charpoly_fmpq(J)
    col = routh_first_col(cp)
    signs, nsc = sign_changes([z for z in col if not isinstance(z, str)])
    return dict(signs=signs, sign_changes=nsc, zero_pivot=any(isinstance(z, str) for z in col)), J


def mp_eigs(J, dps=80):
    mp.mp.dps = dps
    M = mp.matrix([[mp.mpf(e.numerator) / mp.mpf(e.denominator) for e in row] for row in J])
    ev, _ = mp.eig(M)
    return sorted(ev, key=lambda z: float(mp.re(z)))


def top(ev, k=4):
    return [(float(mp.re(z)), float(mp.im(z))) for z in ev[-k:]]


def witness_32():
    c = [F(31, 100000), F(30, 100000), F(29, 100000), F(161, 100000), F(160, 100000)]
    a = [F(279, 10000), F(207, 10000), F(3, 10000), F(365, 10000), F(3, 10000)]
    b = [F(1, 10 ** 7)] * 5
    E = [F(49, 10), F(263, 100)]
    R = Ring(arcs_to_g((3, 2)))
    x = equilibrium_from_flux(R, a, b, c, F(1), E)
    rep, J = routh_report(R, x, a, b, c)
    ev = mp_eigs(J)
    rep['top4_eigs'] = top(ev)
    rep['strict_order'] = bool(c[0] > c[1] > c[2] and c[3] > c[4])
    rep['conservation_totals'] = [str(t) for t in R.totals(x)]
    # equilibrium check
    rep['f_at_x_is_zero'] = all(z == 0 for z in R.f(x, a, b, c))
    return rep


def witness_33():
    cc = [F(11, 10), F(21, 20), F(1)]
    c = cc + cc
    a = [F(100), F(100), F(1, 100)] * 2
    b = [F(1, 10), F(1, 10), F(100)] * 2
    E = [F(1), F(1)]
    R = Ring(arcs_to_g((3, 3)))
    x = equilibrium_from_flux(R, a, b, c, F(100), E)
    rep, J = routh_report(R, x, a, b, c)
    ev = mp_eigs(J)
    rep['top4_eigs'] = top(ev)
    rep['f_at_x_is_zero'] = all(z == 0 for z in R.f(x, a, b, c))
    return rep


def witness_abab():
    g = [0, 1, 0, 1]
    R = Ring(g)
    out = {}
    # off-equilibrium (from stored JSON): states (S,E) only; C irrelevant for J
    d = json.load(open(PROJECT / 'search/universal_ring/data/k3_abab_rhp_results.json'))['abab']
    o = d['offeq_ordered_c']
    c = [F(s) for s in o['c']]; a = [F(s) for s in o['a']]; b = [F(s) for s in o['b']]
    E = [F(s) for s in o['E']]; S = [F(s) for s in o['S']]
    x = [0] * R.nsp
    for i in range(4):
        x[R.iS(i)] = S[i]; x[R.iC(i)] = F(1)
    for j in range(2):
        x[R.iE(j)] = E[j]
    rep, J = routh_report(R, x, a, b, c)
    rep['top2_eigs'] = top(mp_eigs(J), 2)
    rep['ordering_c1_gt_c3_and_c2_gt_c4'] = bool(c[0] > c[2] and c[1] > c[3])
    rep['f_at_x_is_zero(not_equilibrium)'] = all(z == 0 for z in R.f(x, a, b, c))
    out['offeq_ordered'] = rep
    # equilibrium witness c1<c3 (a,b,E from the comments of certify_k3_abab_and_rhp.py)
    c = [F(137, 10000), F(835, 10000), F(13073, 100), F(1659, 1000)]
    a = [F(13261, 100), F(1752, 10000), F(3728, 10000), F(11253, 10000)]
    b = [F(139, 10000), F(212, 10000), F(21392, 10000), F(2718, 10000)]
    E = [F(1909, 10000), F(9215, 10000)]
    x = equilibrium_from_flux(R, a, b, c, F(1), E)
    rep, J = routh_report(R, x, a, b, c)
    rep['top2_eigs'] = top(mp_eigs(J), 2)
    rep['f_at_x_is_zero'] = all(z == 0 for z in R.f(x, a, b, c))
    out['eq_c1_lt_c3'] = rep
    # factorization breaking for ABAB: compare lam*charpoly(J_red) with prod(L)-prod(N) built from the two 'virtual' arcs?  symbolic test
    return out


def abab_factorization_symbolic():
    """Show that for g=[0,1,0,1] the arc-block structure of Jtilde is NOT block-cyclic (cross-coupling between steps sharing an enzyme),
    and that the contiguous-arc formula fails even at c_0 = 0 (cut)."""
    from sympy.polys.matrices import DomainMatrix
    g = [0, 1, 0, 1]
    R = Ring(g)
    n = 4
    r = sp.symbols('r0:4', positive=True); q = sp.symbols('q0:4', positive=True)
    b = sp.symbols('b0:4', nonnegative=True); c = sp.symbols('c0:4', positive=True)
    Cs = sp.symbols('C0:4', positive=True)
    x = [0] * R.nsp
    for i in range(n):
        x[R.iS(i)] = q[i] / r[i]; x[R.iC(i)] = Cs[i]
    for j in range(2):
        x[R.iE(j)] = sp.Integer(1)
    Jt = sp.Matrix(R.Jtilde(x, list(r), list(b), list(c))).applyfunc(sp.cancel)
    # nonzero cross pattern: which (row i, col l) with g[i]!=... in terms of steps
    # enzyme coupling: dC_i / dC_l with g[i]==g[l], i != l   (same enzyme, different step) -> non-adjacent coupling
    cross = []
    for i in range(n):
        for l in range(n):
            if i != l and g[i] == g[l] and Jt[n + i, n + l] != 0:
                cross.append((i, l))
    # characteristic polynomial and the 'product-of-two-transfer' formula for the cyclic ring under the A-B-A-B arc view fails:
    dm = DomainMatrix.from_Matrix(Jt)
    cp = [dm.domain.to_sympy(cc) for cc in dm.charpoly()]
    P = sp.expand(sum(cc * lam ** (2 * n - t) for t, cc in enumerate(cp)))
    # "virtual factorization": treat enzyme A as arc {0,2} and enzyme B as arc {1,3}; the natural cyclic-arc formula would predict
    # block structure where J~ minus the 4 catalytic inputs is block diagonal in (arc A | arc B). Test:
    Jc = Jt.copy()
    for i in range(n):
        Jc[i, n + (i - 1) % n] -= c[(i - 1) % n]  # remove all four catalytic inputs c_{i-1} C_{i-1} into S_i
    idxA = [0, 2, n + 0, n + 2]; idxB = [1, 3, n + 1, n + 3]
    off = [(u, v) for u in idxA for v in idxB if Jc[u, v] != 0] + [(u, v) for u in idxB for v in idxA if Jc[u, v] != 0]
    # Is the catalytic-cut matrix block diagonal w.r.t. (A|B)?  -> yes (enzyme sharing is within A or within B).
    # The failure is instead that the catalytic inputs go A->B->A with TWO inputs into each enzyme block => rank-2 coupling, no scalar transfer function.
    # test: det(lam I - J~) - L_A L_B at c_0 = 0 (cut step 0):
    sub0 = {c[0]: 0}
    cut = sp.expand(P.subs(sub0))
    # L_A, L_B : charpoly of diagonal blocks of Jc restricted to arc A (steps 0,2) and arc B (steps 1,3) -- the isolated enzyme blocks
    LA = sp.Poly(sp.expand(sp.Matrix(Jc).extract(idxA, idxA).charpoly(lam).as_expr()), lam).as_expr()
    LB = sp.Poly(sp.expand(sp.Matrix(Jc).extract(idxB, idxB).charpoly(lam).as_expr()), lam).as_expr()
    diff = sp.expand(cut - sp.expand(LA * LB).subs(sub0))
    # at c_0=0 and also all other c kept, the cyclic loop is cut so the ring is a chain; for a genuinely CUT ring (one catalytic edge removed)
    # the spectrum should be that of the isolated arcs only if the cut breaks ALL feedback. In A-B-A-B cutting one edge leaves paths A->B->A->B (chain).
    # We therefore test the contiguous-arc identity directly: lam*det(lam I - Jred) == L_A L_B - N_A N_B is meaningless here (no scalar N);
    # report the more pertinent facts: cross terms exist and cut-difference is non-zero.
    return dict(same_enzyme_noncontiguous_coupling_pairs=cross, nonzero_diff_at_c0_cut=bool(diff != 0),
                lam_powers_in_diff=sorted({int(m_[0]) for m_ in sp.Poly(diff, lam).monoms()}),
                lam1_coeff_c1c2c3_poly=str(sp.factor(sp.Poly(diff, lam).coeff_monomial(lam)))[:300])


# ---------------------------------------------------------------- complex Hopf pairs by own homotopy
def build_numeric_J(R, S, E, a, b, c):
    x = [0.0] * R.nsp
    for i in range(R.n):
        x[R.iS(i)] = S[i]; x[R.iC(i)] = 1.0
    for j in range(R.m):
        x[R.iE(j)] = E[j]
    return np.array(R.Jred(x, list(a), list(b), list(c)), dtype=float)


def rational_J_from_params(R, a, b, c, v, E):
    x = equilibrium_from_flux(R, a, b, c, v, E)
    return R.Jred(x, a, b, c), x


def arb_eig(J, prec_bits=800):
    flint.ctx.prec = prec_bits
    n = len(J)
    M = flint.acb_mat([[flint.acb(flint.arb(flint.fmpq(e.numerator, e.denominator))) for e in row] for row in J])
    ev = M.eig(nonstop=False)
    return ev


def hopf_homotopy_32():
    R = Ring(arcs_to_g((3, 2)))
    c_tgt = np.array([31, 30, 29, 161, 160]) / 1e5
    a_tgt = np.array([279, 207, 3, 365, 3]) / 1e4
    b_tgt = np.ones(5) * 1e-7
    E_tgt = np.array([4.9, 2.63])
    c_base = np.array([1.0, 0.9, 0.8, 1.0, 0.9]); a_base = np.ones(5); b_base = np.ones(5) * 0.1; E_base = np.ones(2)
    best = None
    for s in np.linspace(0, 1, 1201):
        cv = c_base ** (1 - s) * c_tgt ** s
        av = a_base ** (1 - s) * a_tgt ** s
        bv = b_base ** (1 - s) * b_tgt ** s
        Ev = E_base ** (1 - s) * E_tgt ** s
        Cv = 1 / cv
        Sv = [(bv[i] + cv[i]) / (av[i] * cv[i]) / Ev[R.g[i]] for i in range(5)]
        x = [0.0] * R.nsp
        for i in range(5):
            x[R.iS(i)] = Sv[i]; x[R.iC(i)] = Cv[i]
        for j in range(2):
            x[R.iE(j)] = Ev[j]
        J = np.array(R.Jred(x, list(av), list(bv), list(cv)), dtype=float)
        ev = np.linalg.eigvals(J)
        cplx = [z for z in ev if z.real > 1e-9 and abs(z.imag) > 1e-9]
        if cplx:
            sc = max(z.real for z in cplx)
            if best is None or sc > best[0]:
                best = (sc, s, cv, av, bv, Ev)
            # keep scanning a bit to pick the better margin
    if best is None:
        return dict(found=False)
    sc, s, cv, av, bv, Ev = best
    rat = lambda arr: [F(float(v)).limit_denominator(2000) for v in arr]
    c, a, b, E = rat(cv), rat(av), rat(bv), rat(Ev)
    # make sure b>0 and strict ordering survive rounding
    J, x = rational_J_from_params(R, a, b, c, F(1), E)
    ok_order = bool(c[0] > c[1] > c[2] and c[3] > c[4]) and all(bb > 0 for bb in b)
    rep, _ = routh_report(R, x, a, b, c)
    try:
        ev = arb_eig(J, 1200)
        enc = [(str(z.real.str(12)), str(z.imag.str(12))) for z in ev]
        cplx = [z for z in ev if z.real > 0 and (z.imag > 0 or z.imag < 0)]
        rig = dict(complex_RHP_pairs_certified=len(cplx), enclosures=[(z.real.str(8), z.imag.str(8)) for z in cplx])
    except Exception as e:
        rig = dict(error=str(e))
    return dict(found=True, s=float(s), float_max_re_complex=float(sc), c=[str(v) for v in c], a=[str(v) for v in a], b=[str(v) for v in b], E=[str(v) for v in E],
                strict_order_b_pos=ok_order, routh=rep, arb=rig)


def hopf_homotopy_33():
    R = Ring(arcs_to_g((3, 3)))
    c = np.array([1.1, 1.05, 1.0] * 2)
    a_tgt = np.array([100.0, 100.0, 0.01] * 2); b_tgt = np.array([0.1, 0.1, 100.0] * 2)
    a_base = np.ones(6); b_base = np.ones(6) * 0.1
    best = None
    for s in np.linspace(0, 1, 2001):
        av = a_base ** (1 - s) * a_tgt ** s; bv = b_base ** (1 - s) * b_tgt ** s
        Ev = np.ones(2)
        Cv = 100.0 / c
        Sv = [(bv[i] + c[i]) * 100.0 / c[i] / (av[i] * Ev[R.g[i]]) for i in range(6)]
        x = [0.0] * R.nsp
        for i in range(6):
            x[R.iS(i)] = Sv[i]; x[R.iC(i)] = Cv[i]
        for j in range(2):
            x[R.iE(j)] = Ev[j]
        J = np.array(R.Jred(x, list(av), list(bv), list(c)), dtype=float)
        ev = np.linalg.eigvals(J)
        cplx = [z for z in ev if z.real > 1e-9 and abs(z.imag) > 1e-9]
        if cplx:
            sc = max(z.real for z in cplx)
            if best is None or sc > best[0]:
                best = (sc, s, av, bv)
    if best is None:
        return dict(found=False)
    sc, s, av, bv = best
    rat = lambda arr: [F(float(v)).limit_denominator(5000) for v in arr]
    cr = [F(11, 10), F(21, 20), F(1)] * 2
    a, b = rat(av), rat(bv)
    J, x = rational_J_from_params(R, a, b, cr, F(100), [F(1), F(1)])
    rep, _ = routh_report(R, x, a, b, cr)
    try:
        ev = arb_eig(J, 1500)
        cplx = [z for z in ev if z.real > 0 and (z.imag > 0 or z.imag < 0)]
        rig = dict(complex_RHP_pairs_certified=len(cplx), enclosures=[(z.real.str(8), z.imag.str(8)) for z in cplx])
    except Exception as e:
        rig = dict(error=str(e))
    return dict(found=True, s=float(s), float_max_re_complex=float(sc), a=[str(v) for v in a], b=[str(v) for v in b], c=[str(v) for v in cr],
                strict_order_b_pos=all(bb > 0 for bb in b), routh=rep, arb=rig)


# ---------------------------------------------------------------- slow (2,2,2)
def slow_222_routh(arms, rhos, label):
    """arms: list of (p1,p2,t1,t2,c2) Fractions; use my own slow-arc polynomials L~, N~ from c2.slow_pass derivation."""
    rs, slowarcs = c2.slow_pass()
    Lt, Nt, (phi, th, c) = slowarcs[2]
    Lp = 1; Np = 1
    for (p1, p2, t1, t2, c2v), rho in zip(arms, rhos):
        sub = {phi[0]: sp.Rational(p1.numerator, p1.denominator), phi[1]: sp.Rational(p2.numerator, p2.denominator),
               th[0]: sp.Rational(t1.numerator, t1.denominator), th[1]: sp.Rational(t2.numerator, t2.denominator),
               c[1]: sp.Rational(c2v.numerator, c2v.denominator), c[0]: sp.Rational(rho.numerator, rho.denominator) * sp.Rational(c2v.numerator, c2v.denominator)}
        Lp *= Lt.subs(sub); Np *= Nt.subs(sub)
    poly = sp.Poly(sp.expand((Lp - Np) / lam), lam)
    co = [F(int(z.p), int(z.q)) for z in poly.all_coeffs()]
    col = routh_first_col(co)
    signs, nsc = sign_changes([z for z in col if not isinstance(z, str)])
    mp.mp.dps = 80
    deg = len(co) - 1
    roots = mp.polyroots([mp.mpf(z.numerator) / z.denominator for z in co], maxsteps=500, extraprec=400)
    roots = sorted(roots, key=lambda z: float(mp.re(z)))
    return dict(label=label, rhos=[str(r_) for r_ in rhos], prod_rho=str(sp.prod([sp.Rational(r_.numerator, r_.denominator) for r_ in rhos])), signs=signs, n_rhp=nsc,
                top_roots=[(float(mp.re(z)), float(mp.im(z))) for z in roots[-2:]])


def slow_222_my_optimization(seed=7):
    """my own search for (1/2,2,2): optimise (phi1,phi2,th1,th2,c2) per arm (c2 of arm 1 normalised)."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    rhos = [0.5, 2.0, 2.0]

    def poly_from(z):
        PL = np.array([1.0]); PN = np.array([1.0])
        for j, rho in enumerate(rhos):
            zz = z[5 * j:5 * j + 5]
            p1 = 1 / (1 + np.exp(-np.clip(zz[0], -12, 12))); p2 = 1 / (1 + np.exp(-np.clip(zz[1], -12, 12)))
            t1 = np.exp(np.clip(zz[2], -12, 12)); t2 = np.exp(np.clip(zz[3], -12, 12))
            c2 = 1.0 if j == 0 else np.exp(np.clip(zz[4], -8, 8)); c1 = rho * c2
            D = 1 + t1 + t2; k = c1 * c2 * p1 * p2
            a = c1 * p1 * (1 + t2) + c1 * t1 * p2 + c2 * p2 * (1 + t1); wv = c2 * t2 * p1
            PL = np.convolve(PL, [D, a, k]); PN = np.convolve(PN, [0.0, -wv, k])
        return PL - PN

    def obj(z):
        P = poly_from(z)[:-1]
        r = np.roots(P)
        return -float(np.max(r.real) / (np.max(np.abs(r)) + 1e-300))
    best = (1e9, None)
    for _ in range(30):
        z0 = rng.uniform(-6, 6, 15)
        res = minimize(obj, z0, method='Nelder-Mead', options=dict(maxiter=6000, xatol=1e-9, fatol=1e-12))
        if res.fun < best[0]:
            best = (res.fun, res.x)
    z = best[1]
    arms = []
    for j in range(3):
        zz = z[5 * j:5 * j + 5]
        p1 = 1 / (1 + np.exp(-zz[0])); p2 = 1 / (1 + np.exp(-zz[1])); t1 = np.exp(zz[2]); t2 = np.exp(zz[3]); c2 = 1.0 if j == 0 else np.exp(zz[4])
        arms.append(tuple(F(float(f'{v:.5g}')).limit_denominator(10 ** 6) for v in (p1, p2, t1, t2, c2)))
    return arms, rhos, -best[0]


if __name__ == '__main__':
    t0 = time.time()
    OUT['A_k2_discriminant'] = A_k2_discriminant()
    print('A', json.dumps(OUT['A_k2_discriminant']), flush=True)
    OUT['B_32'] = witness_32(); print('B32', OUT['B_32'], flush=True)
    OUT['B_33'] = witness_33(); print('B33', OUT['B_33'], flush=True)
    OUT['B_abab'] = witness_abab(); print('ABAB', OUT['B_abab'], flush=True)
    OUT['abab_symbolic'] = abab_factorization_symbolic(); print('ABAB-sym', OUT['abab_symbolic'], flush=True)
    OUT['C_hopf_32'] = hopf_homotopy_32(); print('H32', OUT['C_hopf_32'], flush=True)
    OUT['C_hopf_33'] = hopf_homotopy_33(); print('H33', OUT['C_hopf_33'], flush=True)
    # given (8/25,1000,1000) params
    arms = [(F(999999, 1000000), F(1, 1000000), F(1, 1000000), F(10000), F(1)),
            (F(1, 10000000), F(999999, 1000000), F(1, 1000000), F(10000), F(3200)),
            (F(1, 10000000), F(999999, 1000000), F(1, 1000000), F(10000), F(3200))]
    OUT['D_slow222_given_8_25'] = slow_222_routh(arms, [F(8, 25), F(1000), F(1000)], 'below_cos5 given params'); print(OUT['D_slow222_given_8_25'], flush=True)
    arms2, rh, sc = slow_222_my_optimization()
    OUT['D_slow222_mine_half_2_2'] = slow_222_routh(arms2, [F(1, 2), F(2), F(2)], 'mine (1/2,2,2)')
    OUT['D_slow222_mine_half_2_2']['arms'] = [[str(v) for v in a_] for a_ in arms2]
    OUT['D_slow222_mine_half_2_2']['float_obj'] = sc
    print(OUT['D_slow222_mine_half_2_2'], flush=True)
    OUT['elapsed_s'] = round(time.time() - t0, 1)
    json.dump(OUT, open(HERE / 'data/c3_boundaries.json', 'w'), indent=1, default=str)
