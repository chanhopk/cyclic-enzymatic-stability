"""Independent read-only checks for the large-R first-order boundary."""

import sympy as sp


def check_equal(left, right, label):
    if sp.cancel(left-right) != 0:
        raise ArithmeticError(label)


def response_and_envelope():
    d, s, t, e, alpha, beta, eps = sp.symbols("d s t e alpha beta eps", real=True)
    r, r0, x, y, tau = sp.symbols("r r0 x y tau", real=True)
    p0 = 1+sp.I*s
    p = p0+eps*d*(sp.I-alpha*s)
    q = 1-beta*d*t+sp.I*(d+t)
    eta = eps*e*t
    # Rewrite eta*B before differentiating, so the eps=0 extension is explicit.
    x_response = (p*q+sp.I*e*(eps*s*q+t*p+s))/(1-sp.I*eta)
    reference = p0*q+sp.I*e*(t*p0+s)
    check_equal(x_response.subs(eps,0),reference,"Per-arm reference")
    check_equal(sp.diff(x_response,alpha)/eps,
                -d*s*(q+sp.I*e*t)/(1-sp.I*eta),"Exact finite-alpha derivative")
    check_equal(sp.diff(x_response,eps).subs(eps,0),
                d*(sp.I-alpha*s)*q+sp.I*e*(s*q+t*d*(sp.I-alpha*s)+t*reference),
                "Exact derivative in 1/R")

    j_alpha = tau*(sp.I-alpha*tau)/(1+sp.I*tau)**4
    derivative = sp.diff(j_alpha,alpha)
    projection = sp.re(derivative)+y*sp.im(derivative)/(1+r)
    expected = -tau**2*(1-6*tau**2+tau**4+4*tau*(tau**2-1)*y/(1+r))/(1+tau**2)**4
    check_equal(projection,expected,"Alpha projection derivative")

    # A negative control outside the localization window.
    off_contact_tau = sp.Rational(1,10)
    off_contact_y = off_contact_tau*(3-off_contact_tau**2)/(1+off_contact_tau**2)**3
    if projection.subs({tau:off_contact_tau,y:off_contact_y,r:sp.Rational(3,10)}) >= 0:
        raise ArithmeticError("Expected reversed alpha sign outside contact localization")

    def phi(ratio):
        return x+y*y/(2*(1+ratio))

    check_equal(phi(r)-r-phi(r0)+r0,
                -(r-r0)*(1+y*y/(2*(1+r)*(1+r0))),"Exact radial r-deficit")
    derivative_ratio = tau*y*(1-x/(1+r0))/(1+y*y/(2*(1+r0)**2))
    check_equal(derivative_ratio.subs(y**2,2*(1+r0)*(r0-x)),
                tau*y*(1+r0-x)/(1+2*r0-x),"Derivative ratio at the contact")
    print("Independent response derivatives, off-contact control, and r-deficit passed.")


def coefficient():
    r,z = sp.symbols("r z")
    f = 2*(1+r)*(r*(1+z)**3-(3*z-1))*(1+z)**3-z*(3-z)**2
    sextic = sp.Poly(16384*r**6-8192*r**5-36864*r**4+28992*r**3
                     +16772*r**2-20469*r+4048,r,domain=sp.QQ)
    interval = (sp.Rational("0.2847205939002"),sp.Rational("0.2847205939003"))
    if not sextic.is_irreducible or sextic.count_roots(*interval)!=1:
        raise ArithmeticError("Irreducible sextic contact isolation")
    linear = sp.Poly(sp.subresultants(f,f.diff(z),z)[-2],z)
    if linear.degree()!=1 or sp.Poly(linear.LC(),r).gcd(sextic).degree()!=0:
        raise ArithmeticError("Unique linear subresultant contact")

    def field(numerator, denominator=1):
        n = sp.Poly(numerator,r,domain=sp.QQ).rem(sextic)
        d = sp.Poly(denominator,r,domain=sp.QQ).rem(sextic)
        return (n*d.invert(sextic)).rem(sextic).as_expr()

    contact = field(-linear.TC(),linear.LC())
    norm = field((1+contact)**3)
    x_contact = field(3*contact-1,norm)
    value = field(field(contact*(3-contact),norm)
                  *field(1+r-x_contact,1+2*r-x_contact))
    refined = sextic.refine_root(*interval,eps=sp.Rational(1,10**50))
    lower,upper = map(sp.Rational,("0.245261250583170461882671",
                                   "0.245261250583170461882672"))
    for difference in (contact-sp.Rational(1,2),1-contact,value-lower,upper-value):
        p = sp.Poly(difference,r,domain=sp.QQ)
        if p.count_roots(*refined)!=0 or p.eval(sum(refined)/2)<=0:
            raise ArithmeticError("Expected positive algebraic sign at the contact")
    print("Exact Sturm signs certify 1/2 < z0 < 1 and both decimal C* endpoints.")


if __name__ == "__main__":
    response_and_envelope()
    coefficient()
