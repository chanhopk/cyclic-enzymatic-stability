"""Critic Wave 11A, target 1b: independent single-arc passivity (k=1,2 full model), k=3 failure witness,
slow-limit derivation / passivity / ring identity for the fast-unbinding limit. Own derivations from ringlib.py only."""
import sys, json, time, itertools, random
from fractions import Fraction
from pathlib import Path
import sympy as sp
from sympy.polys.matrices import DomainMatrix
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ringlib import Ring, arcs_to_g

lam = sp.Symbol('lam')
w = sp.Symbol('w', positive=True)
OUT = {}


def arc_LN(k):
    """own L_k, N_k from the arc block of Jtilde of the single-arc ring (wrap term removed)."""
    R = Ring([0] * k)
    r = sp.symbols(f'r0:{k}', positive=True)
    q = sp.symbols(f'q0:{k}', positive=True)
    b = sp.symbols(f'b0:{k}', nonnegative=True)
    c = sp.symbols(f'c0:{k}', positive=True)
    Cs = sp.symbols(f'C0:{k}', positive=True)
    x = [0] * R.nsp
    for i in range(k):
        x[R.iS(i)] = q[i] / r[i]
        x[R.iC(i)] = Cs[i]
    x[R.iE(0)] = sp.Integer(1)
    Jt = sp.Matrix(R.Jtilde(x, list(r), list(b), list(c))).applyfunc(sp.cancel)
    A = Jt.copy()
    A[0, k + (k - 1)] -= c[k - 1]  # remove wrap-around catalytic input (lives in B C of the factorization)
    # reorder to (S0,C0,S1,C1,...) so first coordinate is S_0 (input), last is C_{k-1} (output)
    order = []
    for i in range(k):
        order += [i, k + i]
    A = A.extract(order, order)
    M = lam * sp.eye(2 * k) - A
    dm = DomainMatrix.from_Matrix(A)
    cp = [dm.domain.to_sympy(cc) for cc in dm.charpoly()]
    L = sp.expand(sum(cc * lam ** (2 * k - t) for t, cc in enumerate(cp)))
    minor = M.copy(); minor.row_del(0); minor.col_del(2 * k - 1)
    dmm = DomainMatrix.from_Matrix(minor)
    N = sp.expand(c[k - 1] * (-1) ** (2 * k - 1) * dmm.domain.to_sympy(dmm.det()))
    return L, N, (r, q, b, c)


def monomial_signs(expr, gens):
    P = sp.Poly(sp.expand(expr), *gens)
    cs = P.coeffs()
    return dict(terms=len(cs), neg=sum(1 for z in cs if z < 0), pos=sum(1 for z in cs if z > 0))


def passivity(L, N):
    Li = sp.expand(L.subs(lam, sp.I * w))
    Ni = sp.expand(N.subs(lam, sp.I * w))
    d = sp.expand(sp.re(Li) ** 2 + sp.im(Li) ** 2 - sp.re(Ni) ** 2 - sp.im(Ni) ** 2)
    return d


def full_model_k12():
    res = {}
    # k=1
    L1, N1, (r, q, b, c) = arc_LN(1)
    d1 = passivity(L1, N1)
    res['k1_L'] = str(L1)
    res['k1_N'] = str(N1)
    res['k1_diff'] = str(sp.factor(d1))
    res['k1_monomials'] = monomial_signs(sp.expand(d1 / w ** 2), (w, *r, *q, *b, *c))
    # k=2
    L2, N2, (r, q, b, c) = arc_LN(2)
    dl = sp.Symbol('dl', nonnegative=True)
    sub = {c[0]: c[1] + dl}
    L2s = sp.expand(L2.subs(sub)); N2s = sp.expand(N2.subs(sub))
    # Routh-Hurwitz of quartic L2s
    co = sp.Poly(L2s, lam).all_coeffs()
    a1, a2, a3, a4 = co[1], co[2], co[3], co[4]
    gens = (*r, *q, *b, c[1], dl)
    H2 = sp.expand(a1 * a2 - a3)
    H3 = sp.expand(a3 * H2 - a1 ** 2 * a4)
    res['k2_L_leading'] = str(co[0])
    res['k2_hurwitz'] = {n: monomial_signs(e, gens) for n, e in dict(a1=a1, a2=a2, a3=a3, a4=a4, H2=H2, H3=H3).items()}
    d2 = passivity(L2s, N2s)
    d2w = sp.Poly(sp.expand(d2 / w ** 2), w)  # polynomial in w (even)
    coeffs_w = {int(mon[0]): cf for mon, cf in zip(d2w.monoms(), d2w.coeffs())}
    res['k2_diff_over_w2_wdegrees'] = sorted(coeffs_w)
    res['k2_diff_coeffs'] = {str(e): monomial_signs(cf, gens) for e, cf in coeffs_w.items()}
    # my own handling of the middle coefficient: C0 + C1 w^2 + C2 w^4 + w^6
    W = sp.Symbol('W', positive=True)
    pw = sp.expand(d2 / w ** 2).subs(w, sp.sqrt(W))
    pw = sp.expand(pw)
    Pw = sp.Poly(pw, W)
    res['k2_diff_in_W_degrees'] = [int(m_[0]) for m_ in Pw.monoms()]
    return res, (L2, N2, (r, q, b, c))


def k3_witness():
    L3, N3, (r, q, b, c) = arc_LN(3)
    vals = {c[0]: sp.Rational(11, 10), c[1]: sp.Rational(21, 20), c[2]: 1,
            r[0]: 1000, r[1]: 1000, r[2]: sp.Rational(1, 1000),
            q[0]: sp.Rational(1, 1000), q[1]: sp.Rational(1, 1000), q[2]: 1000,
            b[0]: sp.Rational(1, 1000), b[1]: sp.Rational(1, 1000), b[2]: sp.Rational(1, 1000)}
    om = sp.Rational(1, 1000)
    Lv = sp.expand(L3.subs(vals).subs(lam, sp.I * om))
    Nv = sp.expand(N3.subs(vals).subs(lam, sp.I * om))
    diff = sp.nsimplify(sp.expand(sp.re(Lv) ** 2 + sp.im(Lv) ** 2 - sp.re(Nv) ** 2 - sp.im(Nv) ** 2))
    ratio = sp.sqrt((sp.re(Lv) ** 2 + sp.im(Lv) ** 2) / (sp.re(Nv) ** 2 + sp.im(Nv) ** 2))
    claimed = sp.Rational(-8214503175689160789616346303133357769019035891, 2500000000000000000000000000000000)
    return dict(diff=str(diff), equals_claimed=bool(diff == claimed), abs_L_over_N=float(ratio), diff_negative=bool(diff < 0))


# ------------------------------------------------------------------ slow limit
def slow_arc_LN(k, full):
    """limit T->oo of L_k/prod(b_i+r_i), N_k/prod(b_i+r_i) under r=T R, q=T Q, b=T B."""
    L, N, (r, q, b, c) = full
    T = sp.Symbol('T', positive=True)
    phi = sp.symbols(f'phi0:{k}', positive=True)
    th = sp.symbols(f'th0:{k}', positive=True)
    s = sp.symbols(f's0:{k}', positive=True)
    sub = {}
    for i in range(k):
        sub[r[i]] = T * phi[i] * s[i]
        sub[q[i]] = T * th[i] * s[i]
        sub[b[i]] = T * (1 - phi[i]) * s[i]
    out = []
    for X in (L, N):
        Xs = sp.expand(X.subs(sub))
        P = sp.Poly(Xs, T)
        assert P.degree() == k, P.degree()
        lead = P.coeff_monomial(T ** k) / sp.prod(s)
        out.append(sp.factor(sp.simplify(lead)))
    return out, (phi, th, c)


def slow_pass():
    res = {}
    Lf, Nf, syms = arc_LN(2)
    (Lt, Nt), (phi, th, c) = slow_arc_LN(2, (Lf, Nf, syms))
    res['L2_slow'] = str(sp.collect(sp.expand(Lt), lam))
    res['N2_slow'] = str(sp.collect(sp.expand(Nt), lam))
    D = 1 + th[0] + th[1]
    k_ = c[0] * c[1] * phi[0] * phi[1]
    a_ = c[0] * phi[0] * (1 + th[1]) + c[0] * th[0] * phi[1] + c[1] * phi[1] * (1 + th[0])
    w_ = c[1] * th[1] * phi[0]
    claimed_L = D * lam ** 2 + a_ * lam + k_
    claimed_N = k_ - w_ * lam
    res['matches_claimed_L'] = sp.expand(Lt - claimed_L) == 0
    res['matches_claimed_N'] = sp.expand(Nt - claimed_N) == 0
    dl = sp.Symbol('dl', nonnegative=True)
    Ls = sp.expand(Lt.subs(c[0], c[1] + dl)); Ns = sp.expand(Nt.subs(c[0], c[1] + dl))
    d = passivity(Ls, Ns)
    q_ = sp.expand(d / w ** 2)
    gens = (w, phi[0], phi[1], th[0], th[1], c[1], dl)
    res['slow_k2_diff_over_w2'] = str(sp.factor(q_))
    res['slow_k2_diff_monomials'] = monomial_signs(q_, gens)
    # without ordering (dl -> negative allowed): show failure when c0<c1
    # slow L2 Hurwitz (quadratic): all coefficients positive
    res['slow_k2_L_coeff_monomials'] = {n: monomial_signs(e, (phi[0], phi[1], th[0], th[1], c[1], dl)) for n, e in
                                       dict(D=sp.Poly(Ls, lam).all_coeffs()[0], a=sp.Poly(Ls, lam).all_coeffs()[1], k=sp.Poly(Ls, lam).all_coeffs()[2]).items()}
    # k=1, k=3 slow limits for ring identity
    out = {}
    out[2] = (Lt, Nt, (phi, th, c))
    for kk in (1, 3):
        full = arc_LN(kk)
        (Lk, Nk), (ph, tt, cc) = slow_arc_LN(kk, full)
        out[kk] = (Lk, Nk, (ph, tt, cc))
    return res, out


def slow_ring_identity(arcs, slowarcs, seed=0, trials=3):
    """det(lam I_n - J_n(U)) * prod D_j == prod L~_j - prod N~_j at random exact rational (K,E,U,c).
    J_n built from the QSS slow manifold by implicit differentiation (own derivation)."""
    rng = random.Random(seed)
    g = arcs_to_g(arcs)
    n = len(g); m = len(arcs)
    ok = True
    for _ in range(trials):
        Kd = [Fraction(rng.randint(1, 30), rng.randint(1, 30)) for _ in range(n)]
        E = [Fraction(rng.randint(1, 30), rng.randint(1, 30)) for _ in range(m)]
        U = [Fraction(rng.randint(1, 30), rng.randint(1, 30)) for _ in range(n)]
        c = [Fraction(rng.randint(1, 30), rng.randint(1, 30)) for _ in range(n)]
        phi = [E[g[i]] / (Kd[i] + E[g[i]]) for i in range(n)]
        th = [U[i] * Kd[i] / (Kd[i] + E[g[i]]) ** 2 for i in range(n)]
        FE = [1 + sum(th[i] for i in range(n) if g[i] == j) for j in range(m)]
        # dC_i/dU_l
        dC = [[Fraction(0)] * n for _ in range(n)]
        for i in range(n):
            j = g[i]
            for l in range(n):
                if g[l] == j:
                    dEdU = -phi[l] / FE[j]
                    dC[i][l] = (phi[i] if i == l else 0) + th[i] * dEdU
        # Udot_i = c_{i-1} C_{i-1} - c_i C_i
        Jn = [[c[(i - 1) % n] * dC[(i - 1) % n][l] - c[i] * dC[i][l] for l in range(n)] for i in range(n)]
        Jsym = sp.Matrix(n, n, lambda i, l: sp.Rational(Jn[i][l].numerator, Jn[i][l].denominator))
        lhs = sp.expand(Jsym.charpoly(lam).as_expr() * sp.prod([1 + sum(th[i] for i in range(n) if g[i] == j) for j in range(m)]).__class__(1))
        # prod D_j
        Dp = sp.prod([sp.Rational((1 + sum(th[i] for i in range(n) if g[i] == j)).numerator, (1 + sum(th[i] for i in range(n) if g[i] == j)).denominator) for j in range(m)])
        lhs = sp.expand(Jsym.charpoly(lam).as_expr() * Dp)
        Lprod = 1; Nprod = 1
        p = 0
        for j, k in enumerate(arcs):
            Lt, Nt, (ph, tt, cc) = slowarcs[k]
            sub = {}
            for i in range(k):
                sub[ph[i]] = sp.Rational(phi[p + i].numerator, phi[p + i].denominator)
                sub[tt[i]] = sp.Rational(th[p + i].numerator, th[p + i].denominator)
                sub[cc[i]] = sp.Rational(c[p + i].numerator, c[p + i].denominator)
            Lprod *= Lt.subs(sub); Nprod *= Nt.subs(sub)
            p += k
        rhs = sp.expand(Lprod - Nprod)
        ok &= sp.expand(lhs - rhs) == 0
    return bool(ok)


if __name__ == '__main__':
    t0 = time.time()
    r12, _ = full_model_k12()
    OUT['full_k12'] = r12
    print(json.dumps(r12, indent=1), flush=True)
    OUT['k3_witness'] = k3_witness()
    print(OUT['k3_witness'], flush=True)
    rs, slowarcs = slow_pass()
    OUT['slow_k2'] = rs
    print(json.dumps(rs, indent=1), flush=True)
    ids = {}
    for arcs in [(2, 1), (2, 2), (2, 1, 1), (3, 1), (2, 2, 2), (3, 2)]:
        if all(k in slowarcs for k in arcs):
            ids[str(arcs)] = slow_ring_identity(arcs, slowarcs, seed=sum(arcs), trials=2)
            print('slow ring identity', arcs, ids[str(arcs)], flush=True)
    OUT['slow_ring_identity'] = ids
    OUT['elapsed_s'] = round(time.time() - t0, 1)
    json.dump(OUT, open(HERE / 'data/c2_arcs_and_slow.json', 'w'), indent=1, default=str)
