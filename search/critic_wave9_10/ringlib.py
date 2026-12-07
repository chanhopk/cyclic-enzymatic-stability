"""Independent (Wave 11A critic) mass-action builder for cyclic distributive phosphorylation rings.

Written from PROBLEM.md only; does NOT import anything from search/universal_ring or search/midpoint_contraction.

Species order: S_0..S_{n-1}, C_0..C_{n-1}, E_0..E_{m-1}.
Step i (0-based) : S_i + E_{g[i]} <-(a_i,b_i)-> C_i --c_i--> S_{i+1 mod n} + E_{g[i]}.
Generic number type (sympy exprs, Fraction, mpmath mpf, ...).
"""
from fractions import Fraction
import itertools


def arcs_to_g(arcs):
    g = []
    for j, k in enumerate(arcs):
        g += [j] * k
    return g


class Ring:
    def __init__(self, g):
        self.g = list(g)
        self.n = len(g)
        self.m = max(g) + 1
        n, m = self.n, self.m
        self.nsp = 2 * n + m
        self.iS = lambda i: i % n
        self.iC = lambda i: n + (i % n)
        self.iE = lambda j: 2 * n + j
        # reactions: (reactant index list, rate-const key, stoich dict)
        self.rxn = []
        for i in range(n):
            e = self.iE(g[i])
            # binding S_i + E -> C_i  (a_i)
            self.rxn.append(([self.iS(i), e], ('a', i), {self.iS(i): -1, e: -1, self.iC(i): +1}))
            # unbinding C_i -> S_i + E (b_i)
            self.rxn.append(([self.iC(i)], ('b', i), {self.iC(i): -1, self.iS(i): +1, e: +1}))
            # catalysis C_i -> S_{i+1} + E (c_i)
            st = {self.iC(i): -1}
            st[self.iS(i + 1)] = st.get(self.iS(i + 1), 0) + 1
            st[e] = st.get(e, 0) + 1
            self.rxn.append(([self.iC(i)], ('c', i), st))

    # ---- full vector field and Jacobian
    def f(self, x, a, b, c):
        d = [0 * x[0]] * self.nsp
        d = [0 for _ in range(self.nsp)]
        kv = {'a': a, 'b': b, 'c': c}
        for reac, (kk, i), st in self.rxn:
            r = kv[kk][i]
            for s in reac:
                r = r * x[s]
            for s, nu in st.items():
                d[s] = d[s] + nu * r
        return d

    def jac_full(self, x, a, b, c):
        N = self.nsp
        J = [[0 for _ in range(N)] for _ in range(N)]
        kv = {'a': a, 'b': b, 'c': c}
        for reac, (kk, i), st in self.rxn:
            for pos, s in enumerate(reac):
                r = kv[kk][i]
                for q, s2 in enumerate(reac):
                    if q != pos:
                        r = r * x[s2]
                for s3, nu in st.items():
                    J[s3][s] = J[s3][s] + nu * r
        return J

    # ---- conservation laws: rows (S_tot ; E_j,tot)
    def cons_rows(self):
        n, m = self.n, self.m
        rows = []
        r = [0] * self.nsp
        for i in range(n):
            r[self.iS(i)] = 1
            r[self.iC(i)] = 1
        rows.append(r)
        for j in range(m):
            r = [0] * self.nsp
            r[self.iE(j)] = 1
            for i in range(n):
                if self.g[i] == j:
                    r[self.iC(i)] = 1
            rows.append(r)
        return rows

    def totals(self, x):
        return [sum(rw[k] * x[k] for k in range(self.nsp)) for rw in self.cons_rows()]

    # ---- reduced chart y = (S_0..S_{n-2}, C_0..C_{n-1}); S_{n-1}, E_j eliminated
    def Bmat(self):
        n, m = self.n, self.m
        ny = 2 * n - 1
        B = [[0] * ny for _ in range(self.nsp)]
        for k in range(n - 1):
            B[self.iS(k)][k] = 1
            B[self.iS(n - 1)][k] = -1
        for i in range(n):
            col = (n - 1) + i
            B[self.iC(i)][col] = 1
            B[self.iS(n - 1)][col] = -1
            B[self.iE(self.g[i])][col] = -1
        return B

    def yidx(self):
        n = self.n
        return [self.iS(k) for k in range(n - 1)] + [self.iC(i) for i in range(n)]

    def Jred(self, x, a, b, c):
        Jf = self.jac_full(x, a, b, c)
        B = self.Bmat()
        yi = self.yidx()
        ny = len(yi)
        N = self.nsp
        # (Pr Jf B)
        res = [[0 for _ in range(ny)] for _ in range(ny)]
        for r_, ri in enumerate(yi):
            for k in range(N):
                if Jf[ri][k] == 0:
                    continue
                for c_ in range(ny):
                    if B[k][c_] != 0:
                        res[r_][c_] = res[r_][c_] + Jf[ri][k] * B[k][c_]
        return res

    def Jtilde(self, x, a, b, c):
        """2n x 2n Jacobian in (S,C) coords with E_j eliminated via enzyme conservation (S_tot NOT eliminated)."""
        n, m = self.n, self.m
        Jf = self.jac_full(x, a, b, c)
        N = self.nsp
        # map (dS, dC) -> full: dE_j = -sum_{i in arc j} dC_i
        T = [[0] * (2 * n) for _ in range(N)]
        for i in range(n):
            T[self.iS(i)][i] = 1
            T[self.iC(i)][n + i] = 1
            T[self.iE(self.g[i])][n + i] = -1
        res = [[0 for _ in range(2 * n)] for _ in range(2 * n)]
        for r_ in range(2 * n):
            for k in range(N):
                if Jf[r_][k] == 0:
                    continue
                for c_ in range(2 * n):
                    if T[k][c_] != 0:
                        res[r_][c_] = res[r_][c_] + Jf[r_][k] * T[k][c_]
        return res


def equilibrium_from_flux(ring, a, b, c, v, E):
    """Exact positive equilibrium parameterised by flux v and free enzyme E_j: C_i=v/c_i, S_i=(b_i+c_i) v/(a_i c_i E_g(i)).
    Returns full state x and totals."""
    n, m = ring.n, ring.m
    x = [0] * ring.nsp
    for i in range(n):
        x[ring.iC(i)] = v / c[i]
        x[ring.iS(i)] = (b[i] + c[i]) * v / (a[i] * c[i] * E[ring.g[i]])
    for j in range(m):
        x[ring.iE(j)] = E[j]
    return x


def to_fmpq(M):
    import flint
    return flint.fmpq_mat([[flint.fmpq(Fraction(e).numerator, Fraction(e).denominator) for e in row] for row in M])


def fr(s):
    return Fraction(s) if not isinstance(s, Fraction) else s


def routh_first_col(coeffs):
    """coeffs high->low (monic or not), Fractions. Returns first column list of the Routh array (Fractions)."""
    n = len(coeffs) - 1
    r1 = coeffs[0::2]
    r2 = coeffs[1::2]
    rows = [list(r1), list(r2)]
    width = len(r1)
    rows[1] += [Fraction(0)] * (width - len(rows[1]))
    for k in range(2, n + 1):
        prev2, prev1 = rows[k - 2], rows[k - 1]
        if prev1[0] == 0:
            return [row[0] for row in rows[:k]] + ['ZERO-PIVOT']
        new = []
        for j in range(width - 1):
            new.append((prev1[0] * prev2[j + 1] - prev2[0] * prev1[j + 1]) / prev1[0])
        new += [Fraction(0)] * (width - len(new))
        rows.append(new)
    return [row[0] for row in rows]


def sign_changes(col):
    s = [1 if x > 0 else (-1 if x < 0 else 0) for x in col]
    return s, sum(1 for u, v in zip(s, s[1:]) if u * v < 0)


def charpoly_fmpq(M):
    """High->low coefficients (Fractions) of det(lam I - M) for a Fraction matrix."""
    Q = to_fmpq(M)
    p = Q.charpoly()
    co = [Fraction(int(cf.p), int(cf.q)) for cf in p.coeffs()]
    return co[::-1]
