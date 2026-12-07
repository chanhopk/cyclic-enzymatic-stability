"""Exact block-pencils and a physical 3+2 spectral crossing."""

from math import prod
from pathlib import Path
import shlex
import sys

import sympy as sp

from lab_utils import write_manifest

Q = sp.Rational
LAMBDA, Y, K, DELTA = sp.symbols("lambda y k delta")
GRID = 10**48


def require(test, message):
    if not test:
        raise ArithmeticError(message)


def arm(p, a, s, e):
    """a=1/c, s=1/x and e is the flux-weighted reciprocal enzyme."""
    m = len(p)
    inside = sum(s[i]*a[j]*prod(p[:i] + p[j+1:]) for i in range(m) for j in range(i,m))
    wrap = sum(s[i]*a[j]*prod(p[j+1:i]) for i in range(m) for j in range(i))
    return sp.expand(prod(p)+LAMBDA*e*inside), sp.expand(1-LAMBDA*e*wrap)


def normalized(a, s, e, blocks, reverse_ratio):
    p = [1+(ai+si)*LAMBDA+ai*si*LAMBDA**2/(1+bi)
         for ai,si,bi in zip(a,s,reverse_ratio,strict=True)]
    arms = [arm([p[i] for i in block], [a[i] for i in block],
                [s[i] for i in block], e[j]) for j,block in enumerate(blocks)]
    numerator = prod(l for l,n in arms)-prod(n for l,n in arms)
    return sp.Poly(sp.cancel(numerator/LAMBDA),LAMBDA)


def physical(a, s, e, blocks, reverse_ratio):
    """Differentiate all elementary fluxes, then restrict in free S and C coordinates."""
    n, m = len(a), len(blocks)
    dim = 2*n+m
    units = [sp.eye(dim)[:,i] for i in range(dim)]
    x = sp.Matrix(sp.symbols(f"x:{dim}"))
    state = s + [1/v for v in e] + a
    rhs = sp.zeros(dim,1)
    totals = sp.zeros(m+1,dim)
    for i in range(n):
        totals[0,i] = totals[0,n+m+i] = 1
    for j, block in enumerate(blocks):
        k = n+j
        totals[1+j,k] = 1
        for i in block:
            c = n+m+i
            totals[1+j,c] = 1
            rate = (1+reverse_ratio[i])*e[j]/s[i]
            bind = units[c]-units[i]-units[k]
            catal = units[(i+1)%n]+units[k]-units[c]
            rhs += bind*(rate*x[i]*x[k]-reverse_ratio[i]*x[c]/a[i])+catal*x[c]/a[i]
    point = dict(zip(x,state,strict=True))
    require(rhs.subs(point, simultaneous=True).applyfunc(sp.cancel) == sp.zeros(dim,1),
            "Physical equilibrium")
    J = rhs.jacobian(x).subs(point, simultaneous=True).applyfunc(sp.cancel)
    keep = tuple(range(1,n))+tuple(range(n+m,dim))
    P = sp.eye(dim)[keep,:]
    elim = sp.Matrix.hstack(units[0],*units[n:n+m])
    lift = P.T-elim*totals*P.T
    j_red = P*J*lift
    require(totals*lift == sp.zeros(m+1,2*n-1) and J*lift == lift*j_red,
            "Stoichiometric tangent")
    return j_red.charpoly(LAMBDA).as_poly()


def verify_physical(a, s, e, blocks, reverse):
    p = normalized(a, s, e, blocks, reverse)
    require(p.degree() == 2*len(a)-1, "Degree after removing conservation")
    physical_poly = physical(a,s,e,blocks,reverse)
    require(sp.Poly(sp.expand(p.monic().as_expr()-physical_poly.as_expr()),LAMBDA).is_zero,
            "Independent physical Jacobian must match block factors")
    return p.monic()


def even_odd(poly):
    return [sum(poly.nth(i)*(-Y)**(i//2) for i in range(j,poly.degree()+1,2)) for j in (0,1)]


def rounded(lo, hi):
    return Q(sp.floor(GRID*lo), GRID), Q(sp.ceiling(GRID*hi), GRID)


def const(v):
    return v, v


def add(A,B):
    return rounded(A[0]+B[0], A[1]+B[1])


def neg(A):
    return -A[1],-A[0]


def sub(A,B):
    return add(A,neg(B))


def mul(A,B):
    pts = [a*b for a in A for b in B]
    return rounded(min(pts),max(pts))


def div(A,B):
    require(B[0]*B[1]>0,"Interval division by unresolved denominator")
    return mul(A,(1/B[1],1/B[0]))


def evaluate(expression, var, box):
    out = const(Q(0))
    for co in sp.Poly(expression,var).all_coeffs():
        out = add(mul(out,box), const(co))
    return out


def routh(coeff):
    """Signs of first column using outward rational arithmetic."""
    size = len(coeff)
    width = (size+1)//2
    previous = coeff[::2]
    current = coeff[1::2] + [const(Q(0))]*(width-len(coeff[1::2]))
    signs = []
    for k in range(size):
        low, high = previous[0]
        require(low*high>0, "Unresolved Routh leading entry")
        signs.append(1 if low>0 else -1)
        if k+2 < size:
            future = [
                sub(previous[j+1], mul(div(previous[0],current[0]),current[j+1]))
                for j in range(width-1)
            ]+[const(Q(0))]
            previous,current = current,future
        else:
            previous = current
    return signs


def display(box, digits=15):
    grid = 10**digits
    out = []
    for n in (sp.floor(grid*box[0]),sp.ceiling(grid*box[1])):
        whole, frac = divmod(abs(int(n)),grid)
        out.append(f"{'-' if n<0 else ''}{whole}.{frac:0{digits}d}")
    return out


def crossing():
    d = Q(1,100)
    sizes = ((0,1,2),(3,4))
    a = [Q(1)]*3+[d,d]
    s = [d,d,Q(1),d*d,d]
    p = verify_physical(a,s,[1/d,K/d**2],sizes,[d]*5)
    p0 = sp.Poly(p.as_expr().subs(K,0),LAMBDA)
    p1 = sp.Poly(sp.diff(p.as_expr(),K),LAMBDA)
    require(sp.expand(p.as_expr()-p0.as_expr()-K*p1.as_expr()) == 0, "Affine crossing family")
    R0,I0 = even_odd(p0)
    R1,I1 = even_odd(p1)
    F = sp.Poly(R0*I1-R1*I0,Y).clear_denoms()[1].primitive()[1]
    require(F.degree()==8 and F.count_roots(1,2)==1, "Exact positive crossing isolator")
    y = F.refine_root(1,2,eps=Q(1,10**44))
    k = div(neg(evaluate(R0,Y,y)),evaluate(R1,Y,y))
    require(Q(141,100)<k[0]<=k[1]<Q(71,50), "Positive physical feedback")
    # The two imaginary equations vanish exactly by F(y)=0 and R1!=0.
    # Coefficients of q7 from p9=(lambda^2+y)q7, in descending order.
    quotient=[]
    for i, coefficient in enumerate(p.all_coeffs()[:8]):
        v=evaluate(coefficient,K,k)
        quotient.append(v if i<2 else sub(v,mul(y,quotient[i-2])))
    signs = routh(quotient)
    require(signs==[1]*8, "Hurwitz complement")

    Re,Im = even_odd(p.diff())
    def eval2(expr):
        out = const(Q(0))
        for co in sp.Poly(expr,K).all_coeffs():
            out=add(mul(out,k),evaluate(co,Y,y))
        return out
    wr,wi=eval2(Re),eval2(Im)
    dr,di=evaluate(R1,Y,y),evaluate(I1,Y,y)
    den=add(mul(wr,wr),mul(y,mul(wi,wi)))
    require(den[0]>0, "Simple imaginary pair")
    slope=div(neg(add(mul(dr,wr),mul(y,mul(di,wi)))),den)
    require(slope[0]>0, "Positive crossing speed")

    rational_p=[co.subs(K,Q(71,50)) for co in p.all_coeffs()]
    require(all(co>0 for co in rational_p), "Positive coefficients at rational point")
    unstable=routh(list(map(const,rational_p)))
    require(sum(u!=v for u,v in zip(unstable,unstable[1:]))==2,
            "The rational point has exactly two open right-half-plane roots")
    return {"y":display(y),"k":display(k),"crossing_slope":display(slope),
            "primitive_y_polynomial":str(F.as_expr()),"quotient_routh_signs":signs,
            "rational_unstable_k":"71/50","unstable_routh_signs":unstable}


def controls():
    for blocks in (((0,1),(2,3)), ((0,),(1,),(2,),(3,))):
        verify_physical(list(map(Q,[1,2,1,3])),[Q(1,3),Q(1,7),Q(2,3),Q(1)],
                        [Q(i+1) for i in range(len(blocks))],blocks,[Q(1),Q(0),Q(2),Q(0)])
    a1,a2,s1,s2,p1,p2,e = sp.symbols("a1 a2 s1 s2 p1 p2 e")
    l,n=arm([p1,p2],[a1,a2],[s1,s2],e)
    require(sp.expand(n-1+LAMBDA*e*s2*a1)==0 and sp.expand(
        l-p1*p2-LAMBDA*e*(s1*a1*p2+s2*a2*p1+s1*a2))==0,"2+2 arm formula")
    # Compute the compactified cubic without dropping a factor at lambda=0.
    d=DELTA
    a=[1,1,1,d,d]
    s=[d,d,1,d*d,d]
    limit=sp.cancel(d*normalized(a,s,[1/d,K/d**2],((0,1,2),(3,4)),[d]*5).as_expr())
    base=K*LAMBDA**3+(1+K)*LAMBDA**2+(3-K)*LAMBDA+3
    require(sp.expand(limit.subs(d,0)-base)==0, "Saturation mechanism")


if __name__ == "__main__":
    controls()
    result=crossing()
    project=Path(__file__).resolve().parents[2]
    command="python3 -B "+shlex.join(sys.argv)
    manifest=write_manifest(project / "experiments/runs/contiguous_cycle_3plus2",
                            project=project.name,track="algebraic",command=command,
                            seed=None,summary=result)
    print("PASS", {k:v for k,v in result.items() if k!="primitive_y_polynomial"})
    print("Manifest:",manifest)
