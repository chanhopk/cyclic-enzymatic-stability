"""Frequency-chart evaluator (T0 numerics) for the 2+2 cyclic network, Project 002.
Per arm (rho; d,s,t,eta,alpha,beta):  a=d/rho, U=alpha*a*s, V=beta*d*t,
 P=1-U+i(a+s), Q=1-V+i(d+t), A=PQ, B=rho+(1+rho)s/t-(alpha+beta)ds+i[d(1+s/t)+(1+rho)s],
 X=(A+i*eta*B)/(1-i*eta).   Imaginary pair at omega>0  <=>  X_K * X_F = 1.
"""
import numpy as np

def arm_X(rho, d, s, t, eta, al, be):
    a = d / rho
    U = al * a * s; V = be * d * t
    P = 1 - U + 1j * (a + s); Q = 1 - V + 1j * (d + t)
    A = P * Q
    B = rho + (1 + rho) * s / t - (al + be) * d * s + 1j * (d * (1 + s / t) + (1 + rho) * s)
    return (A + 1j * eta * B) / (1 - 1j * eta), A, B

# --- direct physical transfer polynomial (flux coords, v=1), for cross-check
def transfer_direct(lam, h, b, c):
    g = [4, 4, 5, 5]
    f = [1 + b[i] / c[i] for i in range(4)]
    r = [f[i] * h[i] for i in range(4)]
    q = [f[i] * h[g[i]] for i in range(4)]
    P = [lam**2 + (r[i] + b[i] + c[i]) * lam + r[i] * c[i] for i in range(4)]
    def L(i, j):
        return P[i]*P[j] + lam*(q[j]*P[i] + q[i]*(P[j] + r[j]*c[i]))
    def N(i, j):
        return r[i]*c[j]*(r[j]*c[i] - q[j]*lam)
    return L(0,1)*L(2,3) - N(0,1)*N(2,3), L(0,1), N(0,1), L(2,3), N(2,3)

def chart_from_flux(omega, h, b, c, arm):
    i, j = (0, 1) if arm == 'K' else (2, 3)
    g = [4, 4, 5, 5]
    f = [1 + b[k] / c[k] for k in range(4)]
    x, y, e = h[i], h[j], h[g[i]]       # v=1
    a = omega / c[i]; d = omega / c[j]; s = omega / x; t = omega / y
    E = e / omega
    rho = c[i] / c[j]
    return dict(rho=rho, d=d, s=s, t=t, eta=E * a * t, al=1 / f[i], be=1 / f[j])

if __name__ == "__main__":
    rng = np.random.default_rng(1)
    worst = 0
    for _ in range(2000):
        h = np.exp(rng.normal(0, 1.5, 6)); b = np.exp(rng.normal(0, 1.5, 4)) * (rng.random(4) < .7)
        c = np.exp(rng.normal(0, 1.0, 4)); om = np.exp(rng.normal(0, 1))
        tot, L12, N12, L34, N34 = transfer_direct(1j * om, h, b, c)
        XK, *_ = arm_X(**chart_from_flux(om, h, b, c, 'K'))
        XF, *_ = arm_X(**chart_from_flux(om, h, b, c, 'F'))
        assert abs(XK - L12 / N12) < 1e-9 * abs(XK), (XK, L12 / N12)
        assert abs(XF - L34 / N34) < 1e-9 * abs(XF)
        worst = max(worst, abs(XK - L12 / N12) / abs(XK), abs(XF - L34 / N34) / abs(XF))
    print("chart == direct transfer ratio; worst rel err", worst)
