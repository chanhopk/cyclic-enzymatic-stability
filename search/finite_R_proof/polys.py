"""Exact polynomial forms of the single-arm gain-phase inequalities (sympy).
Variables per arm: d,s,t>0, e=E*a>0 (eta=e*t), alpha,beta in (0,1].  a=d/rho.
X=(A+i e (tB))/(1-i e t),  tB = rho t P + s (Q+rho) - (alpha+beta) d s t' ... see below (general alpha,beta).
General (alpha,beta):  P=1-alpha*a*s+i(a+s), Q=1-beta*d*t+i(d+t), A=PQ,
 B=rho+(1+rho)s/t-(alpha+beta)ds+i[d(1+s/t)+(1+rho)s]  -> tB = rho t+(1+rho)s-(alpha+beta)d s t+i[d(t+s)+(1+rho)s t]
"""
import sympy as sp
d,s,t,e,al,be,rho,rho0 = sp.symbols('d s t e alpha beta rho rho0', positive=True)
I=sp.I
def arm_parts(rho_, a_=None):
    a=d/rho_
    P=1-al*a*s+I*(a+s); Q=1-be*d*t+I*(d+t); A=sp.expand(P*Q)
    tB=sp.expand(rho_*t+(1+rho_)*s-(al+be)*d*s*t+I*(d*(t+s)+(1+rho_)*s*t))
    return A,tB
def reim(z):
    z=sp.expand(z); return sp.expand(sp.re(z)), sp.expand(sp.im(z))
def K_poly(rho_val, rho0_val):
    """G_K = 2(1+rho0) D (ZR - rho0 D) + ZI^2, Y_K = Z/D, Z=-(1-i eta) conj(Nn), Nn = A + i e tB, eta=e t.  Phi(Y)-rho0 = G/(2(1+rho0)D^2)."""
    A,tB=arm_parts(rho_val)
    Nn=A+I*e*tB
    Nc=sp.conjugate(Nn)
    # all symbols positive real so conjugate is fine
    Z=sp.expand(-(1-I*e*t)*Nc)
    ZR,ZI=reim(Z)
    Nr,Ni=reim(Nn)
    D=sp.expand(Nr**2+Ni**2)
    G=sp.expand(2*(1+rho0_val)*D*(ZR-rho0_val*D)+ZI**2)
    return G,ZI,D
def F_poly(r_val):
    """Y_F=-(Nn)(1+i eta)/(1+eta^2).  Phi_r(Y)-r = H/(2(1+r)(1+eta^2)^2), H = 2(1+r)(1+eta^2)(YR' - r(1+eta^2)) + YI'^2, Y=(YR'+iYI')/(1+eta^2)."""
    A,tB=arm_parts(r_val)
    Nn=A+I*e*tB
    eta=e*t
    Y=sp.expand(-Nn*(1+I*eta))
    YR,YI=reim(Y)
    H=sp.expand(2*(1+r_val)*(1+eta**2)*(YR-r_val*(1+eta**2))+YI**2)
    Nr,Ni=reim(Nn)
    mod=sp.expand(Nr**2+Ni**2-(1+eta**2))   # |X|<1  <=>  mod<0
    return H,YI,mod
if __name__=="__main__":
    G,ZI,D=K_poly(sp.Integer(2),sp.Rational(1,2))
    print("K,b general: nterms",len(sp.Poly(G,d,s,t,e,al,be).terms()), "deg",sp.Poly(G,d,s,t,e,al,be).degree_list())
    Gb=G.subs({al:1,be:1}); P=sp.Poly(Gb,d,s,t,e)
    print("K b=0 R=2: nterms",len(P.terms()),"deg",P.degree_list(), "total",P.total_degree())
