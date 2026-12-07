"""Exact mass-action linearization and Hurwitz determinants, in FLINT."""
from functools import cache
from time import monotonic

from flint import fmpz_mpoly_ctx


def determinant(matrix):
    """Subset dynamic programming for the signed permutation sum."""
    n = len(matrix)

    @cache
    def partial(mask):
        if not mask:
            return 1
        row = matrix[n - mask.bit_count()]
        out = 0
        for j in range(n):
            bit = 1 << j
            if mask & bit and row[j]:
                term = row[j] * partial(mask ^ bit)
                out += -term if (mask & (bit - 1)).bit_count() % 2 else term
        return out

    return partial((1 << n) - 1)


def pencil(lam, r, q, b, c):
    # Chart U_1,U_2,U_3,C_1,...,C_4. U_4=S_tot-sum U_i.
    # U_i'=c_{i-1}C_{i-1}-c_i C_i.
    # C_i'=a_i(U_i-C_i)(E_tot-C_i-C_partner)-(b_i+c_i)C_i.
    jac = [[0] * 7 for _ in range(7)]
    for i in range(3):
        jac[i][3 + (i - 1) % 4] = c[(i - 1) % 4]
        jac[i][3 + i] = -c[i]
    for i in range(4):
        for j in range(3):
            jac[3 + i][j] = -r[i] if i == 3 else int(i == j) * r[i]
        jac[3 + i][3 + i] = -r[i] - q[i] - b[i] - c[i]
        jac[3 + i][3 + (i ^ 1)] = -q[i]
    return [[lam * int(i == j) - jac[i][j] for j in range(7)] for i in range(7)]


def coefficients(poly, context):
    # lambda is the final generator.
    parts = [{} for _ in range(8)]
    for exp, value in poly.terms():
        parts[7 - int(exp[-1])][tuple(exp[:-1])] = value
    return [context.from_dict(x) for x in parts]


def hurwitz(a, k):
    return [[a[2*j-i+1] if 0 <= 2*j-i+1 < len(a) else 0
             for j in range(k)] for i in range(k)]


def scan(name, p):
    values = p.coeffs()
    count = len(values), sum(x < 0 for x in values)
    print(name, *count, flush=True)
    return count


def run(mode):
    if mode == 'relaxed':
        names = tuple(f'{x}{i}' for x in ('r','q','c','b') for i in range(1,5))
    else:
        names = ('h1','h2','h3','h4','EK','EF','c1','c2','c3','c4')
        names += tuple(f'{mode}{i}' for i in range(1,5))
    base = fmpz_mpoly_ctx.get(names)
    ring = fmpz_mpoly_ctx.get(names + ('L',))
    *params, lam = ring.gens()
    if mode == 'relaxed':
        r,q,c,b = [params[i:i+4] for i in range(0,16,4)]
    else:
        h,E,c,scale = params[:4],params[4:6],params[6:10],params[10:]
        f = [1+x for x in scale] if mode == 'phi' else scale
        r = [f[i]*h[i] for i in range(4)]
        q = [f[i]*E[i//2] for i in range(4)]
        b = [(f[i]-1)*c[i] for i in range(4)]
    a = coefficients(determinant(pencil(lam,r,q,b,c)),base)
    assert a[0] == 1
    for i,p in enumerate(a[1:],1):
        scan(f'a{i}',p)
    for k in (2,3,4):
        start = monotonic()
        minor = determinant(hurwitz(a,k))
        count=scan(f'H{k}',minor)
        if mode == 'phi':
            assert count=={2:(1688,0),3:(149518,0),4:(8969129,0)}[k]
        if mode == 'relaxed':
            assert count=={2:(748,0),3:(41570,0),4:(1746148,286)}[k]
        print('seconds',monotonic()-start,flush=True)
        if mode == 'relaxed' and k == 4:
            for exp,val in minor.terms():
                if val < 0:
                    assert all(e==0 for e in exp[12:]) # This coefficient survives b=0.
                    print('first negative exponent / coefficient',tuple(exp),val,flush=True)
                    break
        if mode == 'phi':
            zero_phi=[1]*10+[0]*4
            values=[p(*zero_phi) for p in a]
            assert determinant(hurwitz(values,k))>0


if __name__ == '__main__':
    import sys
    for mode in sys.argv[1:]:
        print(mode,flush=True)
        run(mode)
