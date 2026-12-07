"""Critic Wave 11A, target 2: (a) midpoint identity + affineness (7D 2+2 and 11D 2+2+2, own chart), (b) independent vertex enumeration of the
compatibility polytope in all totals regimes + LP completeness cross-check, (c) boundary-kernel obstruction (Thm 2.1): kernel vectors, symbolic
minors, and generalisation across rings by exact rank."""
import sys, json, time, itertools, random
from fractions import Fraction
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.optimize import linprog
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ringlib import Ring, arcs_to_g

F = Fraction
OUT = {}


# ------------------------------------------------------------------ chart: y = (S_0..S_{n-2}, C_0..C_{n-1}); S_{n-1}, E_j from totals
def full_state_from_y(R, y, Stot, Etot):
    n, m = R.n, R.m
    x = [0] * R.nsp
    for k in range(n - 1):
        x[R.iS(k)] = y[k]
    for i in range(n):
        x[R.iC(i)] = y[n - 1 + i]
    x[R.iS(n - 1)] = Stot - sum(y[k] for k in range(n - 1)) - sum(y[n - 1 + i] for i in range(n))
    for j in range(m):
        x[R.iE(j)] = Etot[j] - sum(y[n - 1 + i] for i in range(n) if R.g[i] == j)
    return x


def f_red(R, y, a, b, c, Stot, Etot):
    x = full_state_from_y(R, y, Stot, Etot)
    fx = R.f(x, a, b, c)
    yi = R.yidx()
    return [fx[i] for i in yi]


def midpoint_identity(arcs):
    t0 = time.time()
    R = Ring(arcs_to_g(arcs)); n = R.n; ny = 2 * n - 1
    a = sp.symbols(f'a0:{n}', positive=True); b = sp.symbols(f'b0:{n}', nonnegative=True); c = sp.symbols(f'c0:{n}', positive=True)
    Stot = sp.Symbol('Stot', positive=True); Etot = list(sp.symbols(f'Et0:{R.m}', positive=True))
    u = sp.symbols(f'u0:{ny}'); v = sp.symbols(f'v0:{ny}')
    fu = sp.Matrix(f_red(R, list(u), list(a), list(b), list(c), Stot, Etot))
    fv = sp.Matrix(f_red(R, list(v), list(a), list(b), list(c), Stot, Etot))
    mid = [(u[k] + v[k]) / 2 for k in range(ny)]
    xm = full_state_from_y(R, mid, Stot, Etot)
    J = sp.Matrix(R.Jred(xm, list(a), list(b), list(c)))
    diff = (fu - fv - J * sp.Matrix([u[k] - v[k] for k in range(ny)])).applyfunc(sp.expand)
    ok_id = all(e == 0 for e in diff)
    # affineness: second derivatives of every entry of J(y) vanish
    ys = sp.symbols(f'y0:{ny}')
    xs = full_state_from_y(R, list(ys), Stot, Etot)
    Jy = sp.Matrix(R.Jred(xs, list(a), list(b), list(c)))
    aff = all(sp.diff(Jy[i, j], ys[k], ys[l]) == 0 for i in range(ny) for j in range(ny) for k in range(ny) for l in range(k, ny)
              if Jy[i, j] != 0)
    # also: J_red(y) agrees with Jacobian of f_red computed by direct differentiation (chart consistency)
    fy = sp.Matrix(f_red(R, list(ys), list(a), list(b), list(c), Stot, Etot))
    Jdirect = fy.jacobian(list(ys))
    ok_chart = (Jdirect - Jy).applyfunc(sp.expand) == sp.zeros(ny, ny)
    return dict(arcs=list(arcs), dim=ny, identity_diff_zero=bool(ok_id), J_affine=bool(aff), Jred_equals_direct_Jacobian_of_f_red=bool(ok_chart), elapsed_s=round(time.time() - t0, 1))


# ------------------------------------------------------------------ vertex enumeration
def enumerate_vertices(R, Stot, Etot):
    rows = R.cons_rows()
    rhs = [Stot] + list(Etot)
    k = len(rows); N = R.nsp
    A = sp.Matrix(rows)
    bvec = sp.Matrix([sp.Rational(z.numerator, z.denominator) for z in rhs])
    verts = set()
    for basis in itertools.combinations(range(N), k):
        Asub = A.extract(list(range(k)), list(basis))
        if Asub.det() == 0:
            continue
        sol = Asub.LUsolve(bvec)
        if any(s < 0 for s in sol):
            continue
        x = [F(0)] * N
        for idx, s in zip(basis, sol):
            x[idx] = F(int(s.p), int(s.q))
        verts.add(tuple(x))
    return sorted(verts)


def lp_completeness(R, Stot, Etot, verts, ntest=400, seed=0):
    rng = np.random.default_rng(seed)
    A = np.array(R.cons_rows(), dtype=float)
    bb = np.array([float(Stot)] + [float(e) for e in Etot])
    V = np.array([[float(z) for z in v] for v in verts])
    worst = 0.0
    for _ in range(ntest):
        obj = rng.normal(size=R.nsp)
        res = linprog(-obj, A_eq=A, b_eq=bb, bounds=[(0, None)] * R.nsp, method='highs')
        assert res.status == 0
        best_vertex = float(np.max(V @ obj))
        worst = max(worst, abs(-res.fun - best_vertex))
    return worst


def vertex_counts():
    out = {}
    R = Ring(arcs_to_g((2, 2)))
    K, Fz = F(5, 2), F(7, 3)
    cases = {'B: S<min (S=1)': F(1), 'min<S<=max (S=12/5)': F(12, 5), 'max<S<K+F (S=4)': F(4), 'S=K+F (=29/6)': F(29, 6), 'A: S>K+F (S=29/3)': F(29, 3)}
    for name, S in cases.items():
        vs = enumerate_vertices(R, S, [K, Fz])
        out[name] = dict(n_vertices=len(vs), lp_max_gap=lp_completeness(R, S, [K, Fz], vs, ntest=300))
        print(name, out[name], flush=True)
    R3 = Ring(arcs_to_g((2, 2, 2)))
    E3 = [F(5, 2), F(7, 3), F(11, 5)]
    for name, S in {'11D B: S=1': F(1), '11D A: S=20': F(20)}.items():
        vs = enumerate_vertices(R3, S, E3)
        out[name] = dict(n_vertices=len(vs), lp_max_gap=lp_completeness(R3, S, E3, vs, ntest=200))
        print(name, out[name], flush=True)
    return out


# ------------------------------------------------------------------ boundary-kernel obstruction
def kernel_and_span(arcs, arc_idx=0, seed=0, nface=40):
    """ring with arc arc_idx of length>=2 and E_tot < S_tot.  On the face E_arc = 0: u = e_{S_a} - e_{S_b} (a,b in arc) must lie in ker J_red(m)
    for ALL m on the face; and the union of im J_red(m) over face vertices+random face points spans R^dim  ==> no P>0 with PJ+J^TP<=0."""
    rng = random.Random(seed)
    R = Ring(arcs_to_g(arcs)); n, m = R.n, R.m; ny = 2 * n - 1
    steps = [i for i in range(n) if R.g[i] == arc_idx]
    assert len(steps) >= 2
    # random positive rational rates
    a = [F(rng.randint(1, 9), rng.randint(1, 9)) for _ in range(n)]
    b = [F(rng.randint(0, 9), rng.randint(1, 9)) for _ in range(n)]
    c = [F(rng.randint(1, 9), rng.randint(1, 9)) for _ in range(n)]
    Etot = [F(rng.randint(1, 5), rng.randint(1, 3)) for _ in range(m)]
    Stot = sum(Etot) + F(rng.randint(1, 5))  # S_tot > every E_tot
    # points on face: E_arc=0: C's of the arc sum to Etot[arc]; other enzymes: random feasible
    def random_face_point():
        x = [F(0)] * R.nsp
        # arc complexes
        w_ = [F(rng.randint(0, 3)) for _ in steps]
        if sum(w_) == 0:
            w_[0] = F(1)
        for s_, wv in zip(steps, w_):
            x[R.iC(s_)] = Etot[arc_idx] * wv / sum(w_)
        for j in range(m):
            if j == arc_idx:
                continue
            fr = F(rng.randint(0, 4), 4)
            cs = [i for i in range(n) if R.g[i] == j]
            wz = [F(rng.randint(0, 3)) for _ in cs]
            if sum(wz) == 0:
                wz[0] = F(1)
            used = Etot[j] * (1 - fr)
            for i_, wv in zip(cs, wz):
                x[R.iC(i_)] = used * wv / sum(wz)
            x[R.iE(j)] = Etot[j] * fr
        x[R.iE(arc_idx)] = F(0)
        rem = Stot - sum(x[R.iC(i)] for i in range(n))
        assert rem > 0
        ws = [F(rng.randint(0, 3)) for _ in range(n)]
        if sum(ws) == 0:
            ws[0] = F(1)
        for i in range(n):
            x[R.iS(i)] = rem * ws[i] / sum(ws)
        return x
    # kernel test: u = e_{S_steps[0]} - e_{S_steps[1]} in chart coordinates (S_{n-1} eliminated)
    def chart_vec_Sdiff(i1, i2):
        uvec = [F(0)] * ny
        for i, sgn in ((i1, 1), (i2, -1)):
            if i < n - 1:
                uvec[i] += sgn
            # i == n-1 is eliminated coordinate: delta S_{n-1} = -(sum of others): represented by -e_{others}... handled below
        return uvec
    # general: delta S_i1 = +1, delta S_i2 = -1 with other S fixed, all C fixed.  In the chart the free coords are S_0..S_{n-2} and S_{n-1}=Stot-...;
    # a move changing S_i1 up and S_i2 down keeps the sum: if i2 = n-1 it is e_{i1}; if i1 = n-1 it is -e_{i2}.
    i1, i2 = steps[0], steps[1]
    uvec = [F(0)] * ny
    if i1 < n - 1:
        uvec[i1] += 1
    if i2 < n - 1:
        uvec[i2] -= 1
    # (if one of them is the eliminated S_{n-1}, the sum constraint is automatically respected)
    kernel_ok = True
    rank_cols = []
    for _ in range(nface):
        x = random_face_point()
        J = sp.Matrix(R.Jred(x, a, b, c))
        kv = J * sp.Matrix([sp.Rational(z.numerator, z.denominator) for z in uvec])
        kernel_ok &= all(z == 0 for z in kv)
        rank_cols.append(J)
    big = sp.Matrix.hstack(*rank_cols)
    rank = big.rank()
    return dict(arcs=list(arcs), arc=arc_idx, dim=ny, kernel_vector_ok_on_face=bool(kernel_ok), rank_of_union_of_images=int(rank), full_rank=bool(rank == ny),
                steps=steps, uvec=[str(z) for z in uvec])


def minor_2x2_symbolic():
    """symbolic 7x7 minors on the K=0 and F=0 faces for 2+2 (own chart y=(S0,S1,S2,C0..C3))."""
    R = Ring(arcs_to_g((2, 2))); n = 4
    a = sp.symbols('a0:4', positive=True); b = sp.symbols('b0:4', nonnegative=True); c = sp.symbols('c0:4', positive=True)
    K, Fz, S = sp.symbols('Ktot Ftot Stot', positive=True)
    res = {}
    # K=0 face vertices with F=Ftot: C0=K or C1=K ; substrate corner i carries S-K
    def vert_J(Kv, Fv, Cvec, Si):
        x = [0] * R.nsp
        for i in range(4):
            x[R.iS(i)] = 0; x[R.iC(i)] = Cvec[i]
        x[R.iS(Si)] = S - sum(Cvec)
        x[R.iE(0)] = Kv; x[R.iE(1)] = Fv
        return sp.Matrix(R.Jred(x, list(a), list(b), list(c)))
    # face K=0 (arc 0 saturated): u = e_{S0}-e_{S1} in chart.
    Js = []
    for Si in range(4):
        Js.append(vert_J(0, Fz, [K, 0, 0, 0], Si))
    ker = all(((J * sp.Matrix([1, -1, 0, 0, 0, 0, 0])).applyfunc(sp.expand) == sp.zeros(7, 1)) for J in Js)
    big = sp.Matrix.hstack(*Js)
    # search 7-subsets of the 28 columns with nonzero determinant that factor as monomial * positive factors
    found = None
    rng = random.Random(3)
    num_point = {a[0]: 2, a[1]: 3, a[2]: 5, a[3]: 7, b[0]: 1, b[1]: 2, b[2]: 3, b[3]: 5, c[0]: 3, c[1]: 5, c[2]: 7, c[3]: 11, K: 2, Fz: 3, S: 9}
    bn = big.subs(num_point)
    cols_all = list(range(28))
    tried = 0
    for _ in range(4000):
        cols = sorted(rng.sample(cols_all, 7))
        if bn.extract(list(range(7)), cols).det() == 0:
            continue
        tried += 1
        d = sp.factor(big.extract(list(range(7)), cols).det())
        facs = sp.factor_list(d)
        # acceptable if every non-numeric factor is a monomial in positive symbols or a power of (S-K)
        ok = True
        for fct, mult in facs[1]:
            if fct.is_Symbol or fct == S - K or fct == K - S:
                continue
            if fct.is_Pow:
                continue
            ok = False
        if ok:
            found = (cols, str(d)); break
        if tried > 60:
            break
    res['K0_kernel_e0_minus_e1'] = bool(ker)
    res['K0_union_rank'] = int(big.rank())
    res['K0_pure_monomial_minor'] = found
    return res


if __name__ == '__main__':
    t0 = time.time()
    OUT['midpoint'] = []
    for arcs in [(2, 2), (2, 1), (2, 2, 2)]:
        r_ = midpoint_identity(arcs); OUT['midpoint'].append(r_); print(r_, flush=True)
    OUT['vertices'] = vertex_counts()
    OUT['kernel_span'] = []
    for arcs in [(2, 2), (2, 1), (3, 1), (3, 2), (2, 2, 2), (2, 1, 1), (4,), (2,)]:
        for arc_idx in range(len(arcs)):
            if arcs[arc_idx] >= 2:
                try:
                    r_ = kernel_and_span(arcs, arc_idx, seed=len(arcs) * 7 + arc_idx, nface=12)
                except Exception as e:
                    r_ = dict(arcs=list(arcs), arc=arc_idx, error=repr(e))
                OUT['kernel_span'].append(r_); print(r_, flush=True)
    OUT['minor_2x2'] = minor_2x2_symbolic(); print(OUT['minor_2x2'], flush=True)
    OUT['elapsed_s'] = round(time.time() - t0, 1)
    json.dump(OUT, open(HERE / 'data/c5_midpoint_polytope.json', 'w'), indent=1, default=str)
