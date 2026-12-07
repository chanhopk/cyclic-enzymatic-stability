"""Interval first Lyapunov coefficient at the ordered 3+2 crossing."""

import hashlib
import json
from pathlib import Path
import shlex
import sys

from mpmath import iv
import sympy as sp

from contiguous_cycle_replay import K, LAMBDA, Q, Y, even_odd, require
from lab_utils import write_manifest

TRACK = Path(__file__).resolve().parent
PROJECT = TRACK.parents[1]
sys.path.insert(0, str(TRACK.parent))
from stage5_fixed_rate_audit import box, inside, nullvector, rational, rounded, solve


def physical_chart():
    """Substitute the three total constraints into the retained physical ODEs."""
    delta = Q(1,100)
    c = [Q(1)]*3+[1/delta]*2
    substrate = [delta,delta,Q(1),delta**2,delta]
    enzyme = [delta,delta**2/K]
    complex_state = [1/rate for rate in c]
    group = [0,0,0,1,1]
    b = [delta*rate for rate in c]
    a = [(1+delta)/(substrate[i]*enzyme[g]) for i,g in enumerate(group)]
    total_s = sum(substrate)+sum(complex_state)
    total_e = [enzyme[g]+sum(complex_state[i] for i in range(5) if group[i]==g)
               for g in range(2)]

    x = sp.symbols("x:9")
    C = x[4:]
    S = (total_s-sum(x), *x[:4])
    E = [total_e[g]-sum(C[i] for i in range(5) if group[i]==g) for g in range(2)]
    binding = [a[i]*S[i]*E[g]-b[i]*C[i] for i,g in enumerate(group)]
    f = sp.Matrix([-binding[i]+c[i-1]*C[i-1] for i in range(1,5)]
                  + [binding[i]-c[i]*C[i] for i in range(5)])
    equilibrium = dict(zip(x,substrate[1:]+complex_state,strict=True))
    require(f.subs(equilibrium,simultaneous=True).applyfunc(sp.cancel)==sp.zeros(9,1),
            "Physical quadratic ODE equilibrium")
    jac = f.jacobian(x).subs(equilibrium,simultaneous=True).applyfunc(sp.cancel)
    hess = [sp.hessian(component,x).applyfunc(sp.expand) for component in f]
    require(all(entry.free_symbols <= {K} for mat in hess for entry in mat),
            "Hessian independent of retained state")
    return jac,hess


def enclose(expr,var,domain):
    def horner(poly):
        value = iv.mpf(0)
        for term in sp.Poly(poly,var).all_coeffs():
            value = value*domain+rational(term)
        return value
    num,den = sp.fraction(sp.cancel(expr))
    den_value=horner(den)
    require(den_value.a>0 or den_value.b<0, "Nonzero evaluation denominator")
    return horner(num)/den_value


def compute():
    iv.dps=120
    reference = PROJECT/"experiments/runs/contiguous_cycle_3plus2/manifest.json"
    raw = reference.read_bytes()
    source = json.loads(raw)["summary"]
    jac,hess=physical_chart()
    p = jac.charpoly(LAMBDA).as_poly()
    p0=sp.Poly(p.as_expr().subs(K,0),LAMBDA)
    p1=sp.Poly(sp.diff(p.as_expr(),K),LAMBDA)
    require(sp.expand(p.as_expr()-p0.as_expr()-K*p1.as_expr())==0,
            "Physical characteristic polynomial affine in k")
    r0,i0=even_odd(p0)
    r1,i1=even_odd(p1)
    F=sp.Poly(r0*i1-r1*i0,Y).clear_denoms()[1].primitive()[1]
    require(F.as_expr()==sp.Poly(source["primitive_y_polynomial"],Y).as_expr(),
            "Frequency eliminant reproduces source")
    original=tuple(map(Q,source["y"]))
    require(F.count_roots(1,2)==1 and F.count_roots(*original)==1,"Source isolator")
    y=box(F.refine_root(*original,eps=Q(1,10**88)))
    k=enclose(-r0/r1,Y,y)
    require(inside(k,list(map(Q,source["k"]))) and y.a>0,"Source positive crossing")
    omega=iv.sqrt(y)

    def numeric(mat):
        return iv.matrix([[enclose(mat[i,j],K,k) for j in range(mat.cols)]
                          for i in range(mat.rows)])
    J=numeric(jac)
    hessians=list(map(numeric,hess))
    q_coeff=[]
    for i,coefficient in enumerate(p.all_coeffs()[:8]):
        value=enclose(coefficient,K,k)
        q_coeff.append(value if i<2 else value-y*q_coeff[i-2])
    require(source["quotient_routh_signs"]==[1]*8,"Original Hurwitz complement")
    for n in range(1,8):
        H=iv.matrix([[q_coeff[2*j-i+1] if 0<=2*j-i+1<=7 else 0
                      for j in range(n)] for i in range(n)])
        require(iv.det(H).a>0, "Positive complementary Hurwitz minor")

    iw=iv.mpc(0,omega)
    critical=J-iw*iv.eye(9)
    for index in range(9):
        try:
            q=nullvector(critical,index)
            ell=nullvector(critical.T,index)
            break
        except ArithmeticError:
            continue
    else:
        raise ArithmeticError("No certified principal puncture")
    pairing=(ell.T*q)[0]
    require(abs(pairing).a>0,"Nonzero left-right pairing")
    slope=((ell.T*numeric(jac.diff(K))*q)[0]/pairing).real
    require(slope.a>0 and inside(slope,list(map(Q,source["crossing_slope"]))),
            "Positive physical crossing slope")

    def B(x,y):
        return iv.matrix([(x.T*mat*y)[0] for mat in hessians])
    qbar=iv.matrix([iv.mpc(z.real,-z.imag) for z in q])
    h20=solve(2*iw*iv.eye(9)-J,B(q,q))
    h11=solve(J,B(q,qbar))
    norm=sum(abs(z)**2 for z in q)
    l1=((ell.T*(B(qbar,h20)-2*B(q,h11)))[0]/pairing).real/(2*omega*norm)
    require(l1.a>0 or l1.b<0,"First Lyapunov coefficient still contains zero")
    return {"spectral_manifest_sha256":hashlib.sha256(raw).hexdigest(),
            "physical_chart":"S2,S3,S4,S5,C1,C2,C3,C4,C5",
            "eigenvector_convention":"Unit Euclidean right eigenvector in physical retained chart",
            "omega":rounded(omega,24),"k":rounded(k,24),"slope":rounded(slope,24),
            "physical_l1":rounded(l1,24),"pairing_modulus":rounded(abs(pairing),15),
            "eigenvector_puncture_one_based":index+1}


if __name__=="__main__":
    result=compute()
    command="python3 -B "+shlex.join(sys.argv)
    manifest=write_manifest(PROJECT/"experiments/runs/contiguous_cycle_criticality",
                            project=PROJECT.name,track="algebraic",command=command,
                            seed=None,summary=result)
    print("PASS",result)
    print("Manifest:",manifest)
