"""Wave 7A Target 2: independent exact replay of Wave 6B's weighted-relative-entropy obstruction.
Only the *data* (rates a,b,c; x*; v_k; mu_k) is read from Wave 6B's JSON; ODE, Jacobian, tangent embedding, quadratic
forms, Hurwitz test and Farkas sum are rebuilt here from PROBLEM.md with exact Fractions.
"""
import json, sys, random, time
from fractions import Fraction as Fr
from pathlib import Path
import mpmath as mp

D = json.load(open(Path(__file__).resolve().parents[2] / 'search/quadrant_gas_proof/data/gw_obstruction_T2.json'))
a = [Fr(s) for s in D['a']]; b = [Fr(s) for s in D['b']]; c = [Fr(s) for s in D['c']]
xs = [Fr(s) for s in D['xs']]
mus = [Fr(s) for s in D['mus']]
vs = [[Fr(s) for s in v] for v in D['vs']]
res = {}

# ---- 1. positivity of all 12 rates and 10 concentrations, rho_K, rho_F exactly
res['rates_positive'] = all(v > 0 for v in a + c) and all(v > 0 for v in b)
res['conc_positive'] = all(v > 0 for v in xs)
rhoK, rhoF = c[0] / c[1], c[2] / c[3]
res['rhoK'] = str(rhoK); res['rhoF'] = str(rhoF)
res['rho_ge_1'] = rhoK >= 1 and rhoF >= 1
res['T_i=(b+c)/c'] = [str((b[i] + c[i]) / c[i]) for i in range(4)]
print(res)
assert res['rates_positive'] and res['conc_positive'] and res['rho_ge_1']

S00, S10, S11, S01, K, F, C1, C2, C3, C4 = xs
a1, a2, a3, a4 = a; b1, b2, b3, b4 = b; c1, c2, c3, c4 = c
# ---- 2. ODE rhs typed from PROBLEM.md -> equilibrium exactly
def f(x):
    S00, S10, S11, S01, K, F, C1, C2, C3, C4 = x
    return [
        -a1*S00*K + b1*C1 + c4*C4,
        -a2*S10*K + b2*C2 + c1*C1,
        -a3*S11*F + b3*C3 + c2*C2,
        -a4*S01*F + b4*C4 + c3*C3,
        (-a1*S00 - a2*S10)*K + (b1 + c1)*C1 + (b2 + c2)*C2,
        (-a3*S11 - a4*S01)*F + (b3 + c3)*C3 + (b4 + c4)*C4,
        a1*S00*K - (b1 + c1)*C1,
        a2*S10*K - (b2 + c2)*C2,
        a3*S11*F - (b3 + c3)*C3,
        a4*S01*F - (b4 + c4)*C4,
    ]
res['equilibrium_exact'] = all(v == 0 for v in f(xs))
print('exact equilibrium:', res['equilibrium_exact'])
assert res['equilibrium_exact']

# Jacobian by exact partial derivatives written out by hand (independent of builder)
def Jac(x):
    S00, S10, S11, S01, K, F, C1, C2, C3, C4 = x
    Z = Fr(0)
    J = [[Z]*10 for _ in range(10)]
    def put(r, cidx, v): J[r][cidx] += v
    # S00' = -a1 S00 K + b1 C1 + c4 C4
    put(0, 0, -a1*K); put(0, 4, -a1*S00); put(0, 6, b1); put(0, 9, c4)
    # S10' = -a2 S10 K + b2 C2 + c1 C1
    put(1, 1, -a2*K); put(1, 4, -a2*S10); put(1, 7, b2); put(1, 6, c1)
    # S11' = -a3 S11 F + b3 C3 + c2 C2
    put(2, 2, -a3*F); put(2, 5, -a3*S11); put(2, 8, b3); put(2, 7, c2)
    # S01' = -a4 S01 F + b4 C4 + c3 C3
    put(3, 3, -a4*F); put(3, 5, -a4*S01); put(3, 9, b4); put(3, 8, c3)
    # K' = (-a1 S00 - a2 S10) K + (b1+c1) C1 + (b2+c2) C2
    put(4, 0, -a1*K); put(4, 1, -a2*K); put(4, 4, -a1*S00 - a2*S10); put(4, 6, b1 + c1); put(4, 7, b2 + c2)
    # F' = (-a3 S11 - a4 S01) F + (b3+c3) C3 + (b4+c4) C4
    put(5, 2, -a3*F); put(5, 3, -a4*F); put(5, 5, -a3*S11 - a4*S01); put(5, 8, b3 + c3); put(5, 9, b4 + c4)
    # C1' = a1 S00 K - (b1+c1) C1 ; ...
    put(6, 0, a1*K); put(6, 4, a1*S00); put(6, 6, -(b1 + c1))
    put(7, 1, a2*K); put(7, 4, a2*S10); put(7, 7, -(b2 + c2))
    put(8, 2, a3*F); put(8, 5, a3*S11); put(8, 8, -(b3 + c3))
    put(9, 3, a4*F); put(9, 5, a4*S01); put(9, 9, -(b4 + c4))
    return J
J = Jac(xs)
def mv(M, v): return [sum(M[i][j]*v[j] for j in range(len(v))) for i in range(len(M))]

# ---- 3. tangent space: v_k (7 reduced coords) -> 10D via the *same* convention (S00,S10,S11,C1..C4 free), but we check
# ker(C_cons) directly, and independently that this embedding spans 7D.
def embed(v):
    S00_, S10_, S11_, C1_, C2_, C3_, C4_ = v
    return [S00_, S10_, S11_, -(S00_+S10_+S11_+C1_+C2_+C3_+C4_), -(C1_+C2_), -(C3_+C4_), C1_, C2_, C3_, C4_]
Ccons = [[1,1,1,1,0,0,1,1,1,1],[0,0,0,0,1,0,1,1,0,0],[0,0,0,0,0,1,0,0,1,1]]
dxs = [embed(v) for v in vs]
res['tangent_in_kernel'] = all(all(sum(r[i]*dx[i] for i in range(10)) == 0 for r in Ccons) for dx in dxs)
res['n_vectors'] = len(vs)
# rank of the 8 embedded vectors (exact), should be 7
import sympy as sp
res['rank_of_vectors'] = sp.Matrix([[sp.Rational(x.numerator, x.denominator) for x in dx] for dx in dxs]).rank()
print('tangent in ker C_cons exactly:', res['tangent_in_kernel'], '; rank', res['rank_of_vectors'])
assert res['tangent_in_kernel']

# ---- 4. quadratic forms q_i(v) = delta_i (J delta)_i / x*_i and Farkas sum
# Gdot_w(x*+eps*delta) = sum_i w_i ln(1+eps delta_i/x_i*) f_i(x*+eps delta) = eps^2 sum_i w_i delta_i (J delta)_i / x_i* + O(eps^3)
comb = [Fr(0)]*10
qk = []
for mu, dx in zip(mus, dxs):
    Jd = mv(J, dx)
    qi = [dx[i]*Jd[i]/xs[i] for i in range(10)]
    qk.append(qi)
    for i in range(10):
        comb[i] += mu*qi[i]
res['mu_positive'] = all(m > 0 for m in mus)
res['farkas_sum_all_components_positive'] = all(v > 0 for v in comb)
res['min_comb_float'] = float(min(comb))
res['comb_floats'] = [float(v) for v in comb]
print('mu>0:', res['mu_positive'], ' all 10 Farkas components >0:', res['farkas_sum_all_components_positive'], ' min=', res['min_comb_float'])
assert res['mu_positive'] and res['farkas_sum_all_components_positive']
# consequence: for ANY w>=0, w!=0: sum_k mu_k q_w(v_k) = sum_i w_i comb_i > 0 => max_k q_w(v_k) > 0
# check on all 10 coordinate vertices, the conservation-law vectors, and 20000 random w (exact)
rnd = random.Random(7)
def qw(w, k): return sum(w[i]*qk[k][i] for i in range(10))
tests = [[Fr(int(i == j)) for i in range(10)] for j in range(10)]
tests += [[Fr(v) for v in (1,1,1,1,0,0,1,1,1,1)], [Fr(v) for v in (0,0,0,0,1,0,1,1,0,0)], [Fr(v) for v in (0,0,0,0,0,1,0,0,1,1)],
          [Fr(1)]*10, [Fr(v) for v in (1,1,1,1,1,1,0,0,0,0)]]
for _ in range(20000):
    tests.append([Fr(rnd.random()) if rnd.random() < .5 else Fr(0) for _ in range(10)])
bad = 0; minmax = None
for w in tests:
    if all(x == 0 for x in w):
        continue
    m = max(qw(w, k) for k in range(len(vs)))
    if m <= 0: bad += 1
    nm = m / sum(w)
    minmax = nm if minmax is None or nm < minmax else minmax
res['random_w_tested'] = len(tests); res['random_w_with_max_q_nonpositive'] = bad
res['min_over_w_of_max_k_q_normalised'] = float(minmax)
print('w tests:', len(tests), 'violations:', bad, 'min normalized max_k q_w(v_k) =', float(minmax))

# ---- 5. semantic cross-check of the quadratic form with the real ODE at finite eps (mpmath, 80 digits)
mp.mp.dps = 80
def Gdot(w, x):
    fx = f([Fr(v) for v in x]) if False else None
def Gdot_mp(w, dx, eps):
    x = [mp.mpf(xs[i].numerator)/xs[i].denominator + eps*mp.mpf(dx[i].numerator)/dx[i].denominator for i in range(10)]
    # evaluate f at mp numbers
    S00_, S10_, S11_, S01_, K_, F_, C1_, C2_, C3_, C4_ = x
    A = [mp.mpf(v.numerator)/v.denominator for v in a]; B = [mp.mpf(v.numerator)/v.denominator for v in b]; Cc = [mp.mpf(v.numerator)/v.denominator for v in c]
    fx = [
        -A[0]*S00_*K_ + B[0]*C1_ + Cc[3]*C4_,
        -A[1]*S10_*K_ + B[1]*C2_ + Cc[0]*C1_,
        -A[2]*S11_*F_ + B[2]*C3_ + Cc[1]*C2_,
        -A[3]*S01_*F_ + B[3]*C4_ + Cc[2]*C3_,
        (-A[0]*S00_ - A[1]*S10_)*K_ + (B[0]+Cc[0])*C1_ + (B[1]+Cc[1])*C2_,
        (-A[2]*S11_ - A[3]*S01_)*F_ + (B[2]+Cc[2])*C3_ + (B[3]+Cc[3])*C4_,
        A[0]*S00_*K_ - (B[0]+Cc[0])*C1_, A[1]*S10_*K_ - (B[1]+Cc[1])*C2_,
        A[2]*S11_*F_ - (B[2]+Cc[2])*C3_, A[3]*S01_*F_ - (B[3]+Cc[3])*C4_]
    return sum(mp.mpf(w[i]) * mp.log(x[i]/(mp.mpf(xs[i].numerator)/xs[i].denominator)) * fx[i] for i in range(10))
eps = mp.mpf(10)**-12
sem = []
for i in range(10):
    w = [0]*10; w[i] = 1
    vals = [Gdot_mp(w, dxs[k], eps)/eps**2 for k in range(len(vs))]
    ref = [qk[k][i] for k in range(len(vs))]
    sem.append(max(abs(float(vals[k]) - float(ref[k])) / (abs(float(ref[k])) + 1e-30) for k in range(len(vs))))
res['semantic_check_max_rel_err_Gdot_vs_quadratic_form'] = max(sem)
# for the all-ones w and for the conservation-law w=(1,1,1,1,0,0,1,1,1,1): is Gdot>0 along some v_k at tiny eps (true nonlinear ODE)?
for name, w in [('ones', [1]*10), ('S_tot_law', [1,1,1,1,0,0,1,1,1,1]), ('K_tot_law', [0,0,0,0,1,0,1,1,0,0]), ('F_tot_law',[0,0,0,0,0,1,0,0,1,1])]:
    vals = [float(Gdot_mp(w, dxs[k], eps)/eps**2) for k in range(len(vs))]
    res['true_ode_max_Gdot_over_eps2_'+name] = max(vals)
    print(name, 'max_k Gdot/eps^2 (true nonlinear ODE, eps=1e-12):', max(vals))

# ---- 6. exact Hurwitz of J_red at x* (Routh), independent basis
def matmul(A_, B_): return [[sum(A_[i][k]*B_[k][j] for k in range(len(B_))) for j in range(len(B_[0]))] for i in range(len(A_))]
L = [[Fr(0)]*7 for _ in range(10)]
for k, idx in enumerate([0, 1, 2, 6, 7, 8, 9]): L[idx][k] = Fr(1)
for k in range(7): L[3][k] = Fr(-1)
L[4][3] = L[4][4] = Fr(-1); L[5][5] = L[5][6] = Fr(-1)
P = [[Fr(0)]*10 for _ in range(7)]
for k, idx in enumerate([0, 1, 2, 6, 7, 8, 9]): P[k][idx] = Fr(1)
Jr = matmul(P, matmul(J, L))
Jrs = sp.Matrix([[sp.Rational(x.numerator, x.denominator) for x in row] for row in Jr])
lam = sp.Symbol('lam')
cp = sp.Poly(Jrs.charpoly(lam).as_expr(), lam).all_coeffs()
H = sp.zeros(7, 7)
for i in range(7):
    for j in range(7):
        k = 2*(j+1) - (i+1)
        H[i, j] = cp[k] if 0 <= k <= 7 else 0
hd = [H[:k, :k].det() for k in range(1, 8)]
res['hurwitz_minors_positive'] = all(h > 0 for h in hd)
ev = [complex(v) for v in sp.Poly(sp.Matrix(Jrs).charpoly(lam).as_expr(), lam).nroots(n=40, maxsteps=500)]
res['max_Re_eig'] = max(v.real for v in ev)
print('Hurwitz minors all >0:', res['hurwitz_minors_positive'], 'max Re =', res['max_Re_eig'])
json.dump(res, open(sys.argv[1], 'w'), indent=2, default=str)
