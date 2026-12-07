"""Exact local expansion and coefficient replay for the first-order boundary."""

from pathlib import Path
import shlex
import sys

import sympy as sp

from lab_utils import write_manifest

Q = sp.Rational
I = sp.I
r, z, u = sp.symbols("r z u", real=True)
eps, d, s, t, e, alpha, beta = sp.symbols("eps d s t e alpha beta", real=True)
SEXTIC = sp.Poly(16384*r**6-8192*r**5-36864*r**4+28992*r**3
                 +16772*r**2-20469*r+4048, r)


def require(test, message):
    if not test:
        raise ArithmeticError(message)


def mul(a, b):
    corners = [x*y for x in a for y in b]
    return min(corners), max(corners)


def add(a, b):
    return a[0]+b[0], a[1]+b[1]


def div(a, b):
    require(b[0]*b[1] > 0, "Nonzero enclosure denominator")
    return mul(a, (1/b[1], 1/b[0]))


def horner(poly, enclosure):
    result = (Q(0), Q(0))
    for coefficient in poly.all_coeffs():
        result = add(mul(result, enclosure), (coefficient, coefficient))
    return result


def decimal_box(interval, digits=24):
    scale = 10**digits
    integers = (sp.floor(scale*interval[0]), sp.ceiling(scale*interval[1]))
    result = []
    for value in integers:
        whole, fraction = divmod(abs(int(value)), scale)
        result.append(f"{'-' if value < 0 else ''}{whole}.{fraction:0{digits}d}")
    return result


def check_chart():
    p0 = 1+I*s
    q = 1-beta*d*t+I*(d+t)
    p = p0+eps*d*(I-alpha*s)
    eta = eps*e*t
    B = (1/eps+(1+1/eps)*s/t-(alpha+beta)*d*s
         + I*(d*(1+s/t)+(1+1/eps)*s))
    X = (p*q+I*eta*B)/(1-I*eta)
    X0 = p0*q+I*e*(t*p0+s)
    K = d*(I-alpha*s)*q+I*e*(s*q+t*d*(I-alpha*s)+t*X0)
    require(sp.expand(sp.cancel((1-I*eta)*(X-X0)/eps)-K) == 0,
            "Exact compactified response increment")

    k = (u*(I-alpha*u))/(1+I*u)**4
    xx = (3*u**2-1)/(1+u**2)**3
    yy = u*(3-u**2)/(1+u**2)**3
    grad = sp.re(k)+yy*sp.im(k)/(1+r)
    alpha_slope = -u**2 * (1-6*u**2+u**4+4*u*(u**2-1)*yy/(1+r))/(1+u**2)**4
    require(sp.cancel(sp.diff(grad,alpha)-alpha_slope) == 0,
            "Exact alpha slope")
    require(sp.cancel(grad.subs(alpha,1)-u*yy*(1-xx/(1+r))) == 0,
            "Passive increment")
    y_eq = -(1+I*u)**(-3)/(1+I*eps*u)
    passive_derivative = sp.diff(sp.re(y_eq)+sp.im(y_eq)**2/(2*(1+r)),eps).subs(eps,0)
    require(sp.cancel(passive_derivative-grad.subs(alpha,1)) == 0,
            "Derivative of the lower control")


def contact_and_coefficient():
    F = 2*(1+r)*(r*(1+z)**3-(3*z-1))*(1+z)**3-z*(3-z)**2
    subres = sp.subresultants(F, sp.diff(F,z), z)
    require(sp.expand(subres[-1]-23887872*r**2*(1+r)**4*SEXTIC.as_expr()) == 0,
            "Resultant")
    linear = sp.Poly(subres[-2], z)
    den = sp.Poly(linear.LC(), r)
    num = sp.Poly(-linear.TC(), r)
    require(linear.degree() == 1 and den.gcd(SEXTIC).degree() == 0,
            "Unique phase contact")
    # Reconstruct z in QQ[r]/(sextic) and check the contact equations there.
    contact = (num*den.invert(SEXTIC)).rem(SEXTIC)
    for expr in (F, sp.diff(F,z)):
        value = sp.Poly(0,r)
        for coefficient in sp.Poly(expr,z).all_coeffs():
            value = (value*contact+sp.Poly(coefficient,r)).rem(SEXTIC)
        require(value.is_zero, "Contact equations in the algebraic field")
    bracket = (Q("0.2847205939002"), Q("0.2847205939003"))
    require(SEXTIC.is_irreducible and SEXTIC.count_roots(Q(7,25), Q(3,5)) == 1
            and SEXTIC.count_roots(*bracket) == 1, "Unique eligible algebraic root")
    r_box = SEXTIC.refine_root(*bracket, eps=Q(1,10**55))
    z_box = div(horner(num,r_box),horner(den,r_box))
    require(Q(1,2) < z_box[0] <= z_box[1] < 1, "Alpha derivative sign domain")
    one = (Q(1),Q(1))
    z_plus = add(one,z_box)
    polynomial_den = mul(z_plus,mul(z_plus,z_plus))
    x_box = div(add(mul((Q(3),Q(3)),z_box),(Q(-1),Q(-1))),polynomial_den)
    minus_x = (-x_box[1],-x_box[0])
    speed = div(mul(z_box,(3-z_box[1],3-z_box[0])),polynomial_den)
    ratio = div(add(add(one,r_box),minus_x),
                add(add(one,mul((Q(2),Q(2)),r_box)),minus_x))
    C_box = mul(speed,ratio)
    require(Q("0.24526125058317046") < C_box[0] <= C_box[1]
            < Q("0.24526125058317047"), "First-order coefficient enclosure")
    coefficient_box = decimal_box(C_box)
    require(Q(coefficient_box[0]) < C_box[0] <= C_box[1] < Q(coefficient_box[1]),
            "Strict outward decimal enclosure")
    return {"r0": decimal_box(r_box), "z0": decimal_box(z_box),
            "first_order_coefficient": coefficient_box,
            "verification": "exact chart increment, alpha derivative, subresultant and rational enclosures"}


if __name__ == "__main__":
    check_chart()
    summary = contact_and_coefficient()
    command = "python3 -B " + shlex.join(sys.argv)
    project = Path(__file__).resolve().parents[2]
    manifest = write_manifest(project / "experiments/runs/first_order_boundary",
                              project=project.name, track="algebraic",
                              command=command, seed=None, summary=summary)
    print("PASS", summary)
    print("Manifest:", manifest)
