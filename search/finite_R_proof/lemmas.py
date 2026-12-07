"""Job builders for the single-arm lemmas (exact sympy polynomials, rho symbolic, cleared denominators)."""
import sympy as sp
from polys import d,s,t,e,al,be,I,reim
import os
THETA=sp.Rational(os.environ.get('THETA','0'))
rs=sp.Symbol('rs',positive=True)   # arm catalytic ratio rho  (kinase: R; phosphatase: r)
def arm(rho, b0):
    a=d/rho
    A_=al if not b0 else 1; B_=be if not b0 else 1
    P=1-A_*a*s+I*(a+s); Q=1-B_*d*t+I*(d+t); A=sp.expand(P*Q)
    tB=sp.expand(rho*t+(1+rho)*s-(A_+B_)*d*s*t+I*(d*(t+s)+(1+rho)*s*t))
    Nn=sp.expand(A+I*e*tB)
    return Nn
def clear(expr):
    n_,d_=sp.fraction(sp.together(expr)); 
    assert d_.free_symbols<= {rs} and all(c>0 for c in sp.Poly(d_,rs).coeffs()) if d_.free_symbols else True
    return sp.expand(n_)
def K_job(b0):
    """K+: want -G>0 ; infeasible-domain poly: -ZI>0 (Im Y_K<0 means domain Im Y_K>0 violated)"""
    rho=rs; rho0=1/rs; eta=e*t
    Nn=arm(rho,b0); Nr,Ni=reim(Nn)
    D=sp.expand(Nr**2+Ni**2)
    Z=sp.expand(-(1-I*eta)*sp.conjugate(Nn)); ZR,ZI=reim(Z)
    G=2*(1+rho0)*D*(ZR-rho0*D)+(1+THETA)*ZI**2
    return {'main':clear(-G),'inf_ZI':clear(-ZI)}
def LK_job(b0):
    """Im X_K<=0  =>  |X_K|>=R : main = D - R^2(1+eta^2) >0 ; infeasible: N_im>0 (Im X_K>0)."""
    rho=rs; eta=e*t
    Nn=arm(rho,b0); Nr,Ni=reim(Nn)
    D=sp.expand(Nr**2+Ni**2)
    Nim=sp.expand(Ni+eta*Nr)
    return {'main':clear(D-rho**2*(1+eta**2)),'inf_Nim':clear(Nim)}
def F_job(b0):
    """F+: domain Im Y_F>0 (N_im<0) and |X_F|<1 (mod<0). main=H>0; infeasible: N_im>0 ; mod>0."""
    rho=rs; eta=e*t
    Nn=arm(rho,b0); Nr,Ni=reim(Nn)
    D=sp.expand(Nr**2+Ni**2)
    Y=sp.expand(-Nn*(1+I*eta)); YR,YI=reim(Y)
    H=2*(1+rho)*(1+eta**2)*(YR-rho*(1+eta**2))+YI**2
    Nim=sp.expand(Ni+eta*Nr)
    mod=sp.expand(D-(1+eta**2))
    return {'main':clear(H),'inf_Nim':clear(Nim),'inf_mod':clear(mod)}

def LK_job_S(b0, cs=(1,2,3,4)):
    """S-procedure variants: eta*main + c*rho*Nim >0 (c>=0) implies main>0 whenever Nim<=0."""
    rho=rs; eta=e*t
    Nn=arm(rho,b0); Nr,Ni=reim(Nn)
    D=sp.expand(Nr**2+Ni**2)
    Nim=sp.expand(Ni+eta*Nr)
    main=D-rho**2*(1+eta**2)
    job={'main':clear(main),'inf_Nim':clear(Nim)}
    for c in cs: job['S%g'%c]=clear(eta*main+c*rho*Nim)
    return job

def LK_job_C(b0, cs=(1,2,3)):
    """main = c2 eta^2 + 2 c1 eta + c0 ; certify via main, or c0>0 together with c1,c2>0 (checked separately), or Nim>0 (infeasible), or S-variants."""
    rho=rs; eta=e*t
    Nn=arm(rho,b0); Nr,Ni=reim(Nn)
    A=sp.expand(Nn.subs(e,0)); A1,A2=reim(A)
    D=sp.expand(Nr**2+Ni**2)
    Nim=sp.expand(Ni+eta*Nr)
    main=D-rho**2*(1+eta**2)
    c0=sp.expand(A1**2+A2**2-rho**2)
    job={'main':clear(main),'c0':clear(c0),'inf_Nim':clear(Nim)}
    for c in cs: job['S%g'%c]=clear(eta*main+c*rho*Nim)
    return job

def F_job_S(b0, cs=(1,5,20), ces=(1,5,20)):
    """F+ with S-procedure variants: H + c*Nim ,  eta*H + c*Nim  (Nim<0 on the domain)."""
    rho=rs; eta=e*t
    Nn=arm(rho,b0); Nr,Ni=reim(Nn)
    D=sp.expand(Nr**2+Ni**2)
    Y=sp.expand(-Nn*(1+I*eta)); YR,YI=reim(Y)
    H=sp.expand(2*(1+rho)*(1+eta**2)*(YR-rho*(1+eta**2))+YI**2)
    Nim=sp.expand(Ni+eta*Nr)
    mod=sp.expand(D-(1+eta**2))
    job={'main':clear(H),'inf_Nim':clear(Nim),'inf_mod':clear(mod)}
    for c in cs: job['S%g'%c]=clear(H+c*Nim)
    for c in ces: job['E%g'%c]=clear(eta*H+c*Nim)
    return job

def F_job_M(b0, cs=(sp.Rational(1,2),sp.Rational(9,10),1), theta=None):
    theta=THETA if theta is None else theta
    """F+ with the leading-order multiplier derived from the closure expansion:  H + c*eta*(eta*B2+1+r)*Nim  (Nim<0, mu>=0)."""
    rho=rs; eta=e*t
    Nn=arm(rho,b0); Nr,Ni=reim(Nn)
    D=sp.expand(Nr**2+Ni**2)
    Y=sp.expand(-Nn*(1+I*eta)); YR,YI=reim(Y)
    H=sp.expand(2*(1+rho)*(1+eta**2)*(YR-rho*(1+eta**2))+(1+theta)*YI**2)
    Nim=sp.expand(Ni+eta*Nr)
    mod=sp.expand(D-(1+eta**2))
    tB=sp.expand(rho*t+(1+rho)*s-(al+be)*d*s*t+I*(d*(t+s)+(1+rho)*s*t)) if not b0 else sp.expand(rho*t+(1+rho)*s-2*d*s*t+I*(d*(t+s)+(1+rho)*s*t))
    etaB2=e*sp.im(tB)    # eta*Im B = e * Im(tB)
    mu=eta*(etaB2+1+rho)
    job={'main':clear(H),'inf_Nim':clear(Nim),'inf_mod':clear(mod)}
    for c in cs: job['M%s'%c]=clear(H+c*mu*Nim)
    return job

def _AB(b0):
    rho=rs
    Nn=arm(rho,b0); A=sp.expand(Nn.subs(e,0))
    A1,A2=reim(A)
    tB=sp.expand(rho*t+(1+rho)*s-(al+be)*d*s*t+I*(d*(t+s)+(1+rho)*s*t)) if not b0 else sp.expand(rho*t+(1+rho)*s-2*d*s*t+I*(d*(t+s)+(1+rho)*s*t))
    return A1,A2,sp.re(tB),sp.im(tB)
def SC1_job(b0):
    """c1 t = Im(A) Re(tB) - Re(A) Im(tB) > 0   (T3: Re(conj(A) i B)>0)"""
    A1,A2,B1,B2=_AB(b0); return {'c1':clear(sp.expand(A2*B1-A1*B2))}
def SC2_job(b0):
    """c2 t^2 = |tB|^2 - rho^2 t^2 > 0"""
    A1,A2,B1,B2=_AB(b0); return {'c2':clear(sp.expand(B1**2+B2**2-rs**2*t**2))}
def SC0_job(b0):
    """|A|^2 - 1 > 0"""
    A1,A2,B1,B2=_AB(b0); return {'c0':clear(sp.expand(A1**2+A2**2-1))}
