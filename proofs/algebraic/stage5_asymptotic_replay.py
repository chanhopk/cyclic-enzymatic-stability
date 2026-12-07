"""Exact algebra and two transfer controls for the Stage 5 asymptote argument."""

import json
from pathlib import Path
import sys

from mpmath import iv
import sympy as sp

Q = sp.Rational
r, d, s, t, eta, alpha, beta, x, y, z = sp.symbols(
    "r d s t eta alpha beta x y z", real=True
)
a = d / r
P = 1 - alpha * a * s + sp.I * (a + s)
Q_factor = 1 - beta * d * t + sp.I * (d + t)
v0 = d + (1 + r) * s
B0 = r - (alpha + beta) * d * s + sp.I * v0
B = r + (1 + r) * s / t - (alpha + beta) * d * s + sp.I * (v0 + d * s / t)
D = P * (1 + sp.I * beta * d)
C = (1 + r) * s + sp.I * d * s
Y = x + sp.I * y


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def algebra():
    baseline_real = r + (1 + r) * s / t
    modulus_identity = sp.im(B)**2 - 4*d*s*baseline_real
    require(sp.cancel(modulus_identity - (d + (d/t-1-r)*s)**2 - 4*d*s) == 0,
            "Feedback modulus identity")
    lhs = B - sp.I * P * Q_factor / eta - (1 + sp.I / eta) * Y
    rhs = B0 + t / eta * D + C / t + (P * (d - sp.I) - sp.I * Y) / eta - Y
    require(sp.cancel(lhs - rhs) == 0, "Finite phosphatase decomposition")
    tangent = (1 + r) * sp.re(D) + v0 * sp.im(D)
    lower_tangent = r * (1 + r) * (1 + s**2) + d * r * s - d**2 * s * v0
    require(sp.cancel(r * tangent.subs({alpha: 1, beta: 1}) - lower_tangent) == 0,
            "Saturated tangent endpoint")
    require(sp.cancel(sp.diff(tangent, alpha) + a*s*((1+r)+v0*beta*d)) == 0,
            "Tangent alpha derivative")
    require(sp.cancel(sp.diff(tangent, beta) + a*d*(1 + alpha*s*v0)) == 0,
            "Tangent beta derivative")
    margin = sp.re(B0) + v0**2 / (2*(1+r)) - r
    decomposition = (d-(1+r)*s)**2/(2*(1+r))+(2-alpha-beta)*d*s
    require(sp.cancel(margin - decomposition) == 0, "Base parabola decomposition")
    require(4*Q(7,25)*(1+Q(7,25)) > 1, "Passive real-part bound")
    require(Q(7,25)*(1+Q(7,25))**2 > Q(4,27), "Positive tangent lower bound")
    require(1-Q(13,14)**2 > Q(13,64)**2, "Finite correction direction")
    require(1+Q(25,7) < 9, "Three-lag angular branch")

    den = (1 + z)**3
    require(sp.expand(den - 4*(3*z-1) - (z-1)**2*(z+5)) == 0, "Abscissa cap")
    F = 2*(1+r)*(r*den-(3*z-1))*den - z*(3-z)**2
    f = (16384*r**6-8192*r**5-36864*r**4+28992*r**3
         +16772*r**2-20469*r+4048)
    expected = 23887872*r**2*(r+1)**4*f
    require(sp.expand(sp.resultant(F, sp.diff(F, z), z) - expected) == 0,
            "Exact optimizer resultant")
    require(sp.Poly(f, r).count_roots(Q(7,25), Q(3,5)) == 1,
            "Unique optimizer candidate")
    require(F.subs({r: Q(7,25), z: Q(19,25)}) < 0,
            "Strict feasibility in the limiting chart")
    require(sp.Poly(f, r).count_roots(Q("0.2847205939002"), Q("0.2847205939003")) == 1,
            "Claimed decimal bracket")


def rational_control():
    # Positive unbinding fractions lift to b_i=c_i*(1/fraction_i-1) at frequency one.
    setting = {r: Q(3,10), d: Q(1,5), s: Q(9,50), t: 100, eta: 10000,
               alpha: Q(9,10), beta: Q(9,10)}
    target = sp.expand_complex((-(P*Q_factor + sp.I*eta*B)/(1-sp.I*eta)).subs(setting))
    xr, yi = map(sp.cancel, target.as_real_imag())
    rho = setting[r]
    require(rho**2 <= xr**2+yi**2 <= 1 and xr <= Q(13,50) and yi > 0,
            "Physical phosphatase arm meets the target-box inequalities")
    require(xr + yi**2/(2*(1+rho)) > rho, "Finite positive-lag control")


def saved_crossing():
    # Evaluate the actual stored full-model crossing by outward interval arithmetic.
    cert = json.loads(Path(__file__).with_name("MIXED_BOUNDARY_CERTIFICATES.json").read_text())
    row = cert["near_asymptote"]["0.00001"]
    iv.dps = 65
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "search" / "numerical"))
    from certify_hopf import interval_rational
    enzyme = row["isolating_interval"]
    h6 = iv.mpf([interval_rational(Q(enzyme[0])).a, interval_rational(Q(enzyme[1])).b])
    w_lo, w_hi = row["omega_interval"].strip("[]").split(",")
    omega = iv.mpf([w_lo, w_hi.strip()])
    c3 = iv.mpf("0.2849")
    unbind = iv.mpf("0.00001")
    a_f, d_f = omega / c3, omega
    s_f, t_f = omega / iv.mpf("1.275"), omega / iv.mpf("0.000001")
    a_frac, b_frac = c3 / (c3 + unbind), 1 / (1 + unbind)
    eta_f = h6 / omega * a_f * t_f
    p_f = iv.mpc(1 - a_frac*a_f*s_f, a_f+s_f)
    q_f = iv.mpc(1 - b_frac*d_f*t_f, d_f+t_f)
    b_f = iv.mpc(c3+(1+c3)*s_f/t_f-(a_frac+b_frac)*d_f*s_f,
                 d_f*(1+s_f/t_f)+(1+c3)*s_f)
    target = -(p_f*q_f + iv.mpc(0, eta_f)*b_f) / iv.mpc(1, -eta_f)
    require(target.real.b < iv.mpf("0.26").a and target.imag.a > 0,
            "Certified finite-R target phase and abscissa")
    require(abs(target).a > c3.b and abs(target).b < 1,
            "Certified finite-R target gain")
    margin = target.real + target.imag**2 / (2*(1+c3)) - c3
    require(margin.a > 0, "Certified finite-R phosphatase parabola")
    print("Saved (1000, 0.2849) crossing: strictly above the phosphatase parabola.")


if __name__ == "__main__":
    algebra()
    rational_control()
    saved_crossing()
    print("Passed the exact decomposition, tangent and resultant checks, a rational finite arm,"
          " and the strict limiting feasibility control.")
