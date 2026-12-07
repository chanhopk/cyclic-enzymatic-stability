"""Exact checks of the physical arm chart and the cited modulus bound."""
import sympy as sp
from exact import determinant, pencil


def arms(lam,r,q,b,c):
    # After eliminating U, let M = lambda^2 I + lambda B + A D.
    # The leading diagonal blocks give L. The block products in the only
    # inter-arm permutation cycle give N, with the opposite sign.
    p=[lam*(lam+r[i]+b[i]+c[i])+r[i]*c[i] for i in range(4)]
    L=[]; N=[]
    for i,j in ((0,1),(2,3)):
        diagonal=(p[i]+lam*q[i])*(p[j]+lam*q[j])
        offdiagonal=lam*q[i]*(lam*q[j]-r[j]*c[i])
        L.append(diagonal-offdiagonal)
        N.append((-r[i]*c[j])*(lam*q[j]-r[j]*c[i]))
    return L,N


def run():
    lam,*args=sp.symbols('L r1:5 q1:5 b1:5 c1:5')
    r,q,b,c=[args[i:i+4] for i in (0,4,8,12)]
    L,N=arms(lam,r,q,b,c)
    char=determinant(pencil(lam,r,q,b,c))
    assert sp.expand(lam*char-L[0]*L[1]+N[0]*N[1])==0
    omega,d,s,t,e,a,beta,rho=sp.symbols('omega d s t e alpha beta rho',positive=True)
    # h = omega/s,t and E_reciprocal = omega*e/(d/rho).
    c1,c2=omega*rho/d,omega/d
    h1,h2=omega/s,omega/t
    e_recip=omega*e*rho/d
    ll,nn=arms(sp.I*omega,[h1/a,h2/beta]*2,[e_recip/a,e_recip/beta]*2,
               [(1/a-1)*c1,(1/beta-1)*c2]*2,[c1,c2]*2)
    P=1-a*d*s/rho+sp.I*(d/rho+s)
    Q=1-beta*d*t+sp.I*(d+t)
    eta=e*t
    B=rho+(1+rho)*s/t-(a+beta)*d*s+sp.I*(d*(1+s/t)+(1+rho)*s)
    assert sp.cancel(ll[0]*(1-sp.I*eta)-nn[0]*(P*Q+sp.I*eta*B))==0
    assert sp.cancel(nn[0]/(h1*h2*c1*c2/(a*beta))-(1-sp.I*eta))==0
    aa,u,v=sp.symbols('a u v',real=True)
    M=(aa+d)*s+d*t
    L=aa*d*(s+t)+(aa+d)*s*t
    W=aa*s*v+d*t*u
    assert sp.expand(L**2-4*aa*d*s*t*M-
                     (s*(aa*d-(aa+d)*t)+aa*d*t)**2-4*aa**2*d*s*t**2)==0
    assert sp.cancel((M/(aa*t)).subs(aa,d/rho)-(rho+(1+rho)*s/t))==0
    print('physical arm factor, frequency chart, and c2 square identity: PASS')


if __name__=='__main__':
    run()
