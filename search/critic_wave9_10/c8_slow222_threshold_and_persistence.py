"""Critic Wave 11A: (a) numerical (T0) probe of the claimed 'sharp' single-arm threshold cos^5(pi/5)=0.34657 for the 5D slow (2,2,2) limit,
(b) T0 sanity runs for boundary persistence of the full ODE (random rings incl. b_i = 0)."""
import sys, json, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.integrate import solve_ivp
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ringlib import Ring, arcs_to_g

OUT = {}


def arm_polys(p1, p2, t1, t2, c1, c2):
    D = 1 + t1 + t2; k = c1 * c2 * p1 * p2
    a = c1 * p1 * (1 + t2) + c1 * t1 * p2 + c2 * p2 * (1 + t1); w = c2 * t2 * p1
    return np.array([D, a, k]), np.array([0.0, -w, k])


def maxre(z, rhos):
    PL = np.array([1.0]); PN = np.array([1.0])
    for j, rho in enumerate(rhos):
        zz = z[5 * j:5 * j + 5]
        p1 = 1 / (1 + np.exp(-np.clip(zz[0], -16, 16))); p2 = 1 / (1 + np.exp(-np.clip(zz[1], -16, 16)))
        t1 = np.exp(np.clip(zz[2], -16, 16)); t2 = np.exp(np.clip(zz[3], -16, 16))
        c2 = 1.0 if j == 0 else np.exp(np.clip(zz[4], -12, 12))
        L, N = arm_polys(p1, p2, t1, t2, rho * c2, c2)
        PL = np.convolve(PL, L); PN = np.convolve(PN, N)
    P = (PL - PN)[:-1]
    r = np.roots(P / P[0])
    return float(np.max(r.real) / np.max(np.abs(r)))


def logit(p):
    return np.log(p / (1 - p))


def threshold_probe():
    # start from the stored 'below_cos5' construction (arms 2,3 at rho=1000) and re-optimise everything for rho_1 in a sweep
    z0 = np.array([logit(0.999999), logit(1e-6), np.log(1e-6), np.log(1e4), 0.0,
                   logit(1e-7), logit(0.999999), np.log(1e-6), np.log(1e4), np.log(3200),
                   logit(1e-7), logit(0.999999), np.log(1e-6), np.log(1e4), np.log(3200)])
    res = {}
    for rho1 in [0.30, 0.32, 0.34, 0.3466, 0.35, 0.36, 0.40, 0.50]:
        rhos = [rho1, 1000.0, 1000.0]
        best = maxre(z0, rhos); zb = z0
        rng = np.random.default_rng(1)
        for rep in range(6):
            zs = zb + rng.normal(scale=0.3 if rep else 0.0, size=15)
            r_ = minimize(lambda z: -maxre(z, rhos), zs, method='Nelder-Mead', options=dict(maxiter=8000, xatol=1e-9, fatol=1e-14))
            if -r_.fun > best:
                best = -r_.fun; zb = r_.x
        res[str(rho1)] = best
        print('rho1', rho1, 'best max Re/|lam|max =', best, flush=True)
    return res


def persistence_runs():
    rng = np.random.default_rng(7)
    out = []
    for arcs in [(1, 1), (2, 1), (2, 2), (3, 1), (2, 2, 2), (4,)]:
        R = Ring(arcs_to_g(arcs)); n, m = R.n, R.m
        for b0 in (True, False):
            a = np.exp(rng.uniform(-2, 2, n)); c = np.exp(rng.uniform(-2, 2, n)); b = np.zeros(n) if b0 else np.exp(rng.uniform(-2, 2, n))
            Et = np.exp(rng.uniform(-1, 1, m)); St = np.exp(rng.uniform(-1, 2))
            # start ON the boundary of the orthant (many zeros) but with positive totals
            x0 = np.zeros(R.nsp)
            x0[R.iS(0)] = St
            for j in range(m):
                x0[R.iE(j)] = Et[j]

            def rhs(t, x):
                return R.f(list(x), list(a), list(b), list(c))
            sol = solve_ivp(rhs, [0, 400.0], x0, method='Radau', rtol=1e-10, atol=1e-14, dense_output=True)
            ts = np.linspace(100, 400, 200)
            X = np.array([sol.sol(t) for t in ts])
            out.append(dict(arcs=list(arcs), b_zero=b0, min_over_late_window=float(X.min()), min_E=float(X[:, 2 * n:].min())))
    return out


if __name__ == '__main__':
    t0 = time.time()
    OUT['threshold_probe_222'] = threshold_probe()
    OUT['persistence_runs'] = persistence_runs()
    print(json.dumps(OUT['persistence_runs'])[:1500])
    OUT['elapsed_s'] = round(time.time() - t0, 1)
    json.dump(OUT, open(HERE / 'data/c8_slow222_threshold_and_persistence.json', 'w'), indent=1, default=str)
