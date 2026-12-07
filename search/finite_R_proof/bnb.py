"""Generic Bernstein branch-and-bound on a mixed domain.
Axis types: 'c' = compactified (0,inf) via v=u/(1-u), u in [0,1];  'u' = affine interval [lo,hi] (closed).
A *job* is a list of polynomials; box is certified if ANY polynomial of the job has all Bernstein coefficients > 0,
with the exemption rule: coefficients on the layer alpha_k=0 (if lo_k is a domain boundary of a 'c' axis, u=0, i.e. v=0)
and alpha_k=n_k (if hi_k = 1 on a 'c' axis, v=inf) may be >= 0 (they are exactly the face coefficients of points NOT in the open domain).
Float64 prototype with running a-priori rounding bound (each averaging step adds <= u*max|coef|)."""
import numpy as np, sympy as sp, time
from fractions import Fraction
from math import comb
U=2.0**-53
def poly_to_tensor(expr, vars_, types, ranges):
    """exact power tensor of expr in the unit variables u_k, then exact Bernstein tensor (object array of Fractions)."""
    sub={}
    us=[sp.Symbol('u%d'%i) for i in range(len(vars_))]
    for v,u,ty,(lo,hi) in zip(vars_,us,types,ranges):
        if ty=='c': sub[v]=u          # power-basis in v; handled by compact map below
        else: sub[v]=sp.Rational(lo)+(sp.Rational(hi)-sp.Rational(lo))*u
    E=sp.expand(expr.subs(sub,simultaneous=True))
    P=sp.Poly(E,*us); degs=P.degree_list()
    T=np.zeros([n+1 for n in degs],dtype=object); T[...]=Fraction(0)
    for mon,c in P.terms(): T[mon]=Fraction(int(c.p),int(c.q))
    for ax,(ty,n) in enumerate(zip(types,degs)):
        if n==0: continue
        sh=[1]*len(degs)
        if ty=='c':   # compact: bernstein = c_i / C(n,i)
            w=np.array([Fraction(1,comb(n,i)) for i in range(n+1)],dtype=object).reshape(sh[:ax]+[n+1]+sh[ax+1:])
            T=T*w
        else:         # power -> bernstein on [0,1]: b_j = sum_i C(j,i)/C(n,i) p_i
            M=np.array([[Fraction(comb(j,i),comb(n,i)) if i<=j else Fraction(0) for i in range(n+1)] for j in range(n+1)],dtype=object)
            T=np.moveaxis(np.tensordot(M,T,axes=([1],[ax])),0,ax)
    return T,tuple(degs)
class Poly:
    def __init__(self,expr,vars_,types,ranges,name=''):
        T,degs=poly_to_tensor(expr,vars_,types,ranges)
        self.exact=T; self.degs=degs; self.name=name
        self.F=np.array(T,dtype=object).astype(float)    # nearest floats
        self.E0=U*np.abs(self.F)*1.0000001
def avg_split(B,E,ax):
    """de Casteljau at 1/2 along axis ax with per-entry rigorous rounding-error tracking:
    fl((a+b)/2): |err| <= (Ea+Eb)/2 + u*|fl(a+b)|/2*(1+eps)."""
    n=B.shape[ax]-1
    X=np.moveaxis(B,ax,0); Y=np.moveaxis(E,ax,0)
    lb=[X[0]];rb=[X[n]];le=[Y[0]];re_=[Y[n]]; cb=X; ce=Y
    for k in range(1,n+1):
        sb=cb[:-1]+cb[1:]
        ce=((ce[:-1]+ce[1:])*0.5+U*np.abs(sb)*0.5)*(1+1e-12)
        cb=sb*0.5
        lb.append(cb[0]);rb.append(cb[-1]);le.append(ce[0]);re_.append(ce[-1])
    L=np.moveaxis(np.stack(lb,0),0,ax); R=np.moveaxis(np.stack(rb[::-1],0),0,ax)
    LE=np.moveaxis(np.stack(le,0),0,ax); RE=np.moveaxis(np.stack(re_[::-1],0),0,ax)
    return L,LE,R,RE
import itertools
def ok_tensor(B,E,lo_pt,hi_pt):
    """Accept iff all coefficients >= -E (zero-ish ones flagged for exact re-check) and every minimal face of the box that
    contains domain points has a coefficient > E.  lo_pt[k]/hi_pt[k]: is the lower/upper end of the box on axis k a domain point.
    returns (ok, needs_exact)"""
    if (B<-E).any(): return False,False
    zero=(B<=E)
    pos=~zero
    opts=[]
    for k in range(B.ndim):
        n=B.shape[k]-1
        o=[]
        if lo_pt[k]: o.append(slice(0,1))
        if hi_pt[k]: o.append(slice(n,n+1))
        if not o: o.append(slice(0,n+1))
        opts.append(o)
    for combo in itertools.product(*opts):
        if not pos[combo].any(): return False,False
    return True,bool(zero.any())
def bnb(polys, types, ranges, maxboxes=10**6, maxdepth=80, tol_rel=0.0, verbose=True, split_rule='range', tree=None, skip=None):
    """polys: list of Poly (job: certified if any poly positive on box).
    Returns (n_boxes, n_cert, list_of_failed_boxes(depth>maxdepth))"""
    nv=len(types)
    for p in polys: assert len(p.degs)==nv
    stack=[([p.F for p in polys],[p.E0 for p in polys],0,[0.0]*nv,[1.0]*nv)]
    n=cert=nex=deferred=0;fail=[];t0=time.time()
    while stack:
        Bs,errs,dep,lo,hi=stack.pop(); n+=1
        if n>maxboxes:
            fail.append(('maxboxes',lo,hi)); fail+= [('stack',x[3],x[4]) for x in stack]; break
        if skip is not None and skip(lo,hi):
            deferred+=1
            if tree is not None: tree.append(('D',0))
            continue
        lo_b=[not (ty in ('c','o0') and lo[k]==0.0) for k,ty in enumerate(types)]
        hi_b=[not (ty=='c' and hi[k]==1.0) for k,ty in enumerate(types)]
        ok=False
        for idx_ok,(B,e) in enumerate(zip(Bs,errs)):
            o,ux=ok_tensor(B,e,lo_b,hi_b)
            if o: ok=True; nex+=ux; kk=len([1 for _ in ()]) ; break
        if ok:
            cert+=1
            if tree is not None: tree.append(('L',idx_ok))
            continue
        if dep>=maxdepth: fail.append((dep,tuple(lo),tuple(hi))); continue
        # choose axis: max over polys of (range of coefficients along axis) -- the 'first' (main) poly drives
        B0=Bs[0]
        best=-1;ax=0
        for k in range(nv):
            if B0.shape[k]==1 and all(B.shape[k]==1 for B in Bs): continue
            sp_=np.ptp(B0,axis=k).max() if B0.shape[k]>1 else 0
            # also penalise axes that are already narrow in absolute terms (all axes have same u-width scale after dyadic splits)
            sc=sp_*(hi[k]-lo[k])
            if sc>best: best=sc;ax=k
        if tree is not None: tree.append(('S',ax))
        childL=[];childR=[];eL=[];eR=[]
        for B,e in zip(Bs,errs):
            if B.shape[ax]==1: childL.append(B);childR.append(B);eL.append(e);eR.append(e);continue
            L,LE,R,RE=avg_split(B,e,ax); childL.append(L);childR.append(R);eL.append(LE);eR.append(RE)
        mid=(lo[ax]+hi[ax])/2
        h2=list(hi);h2[ax]=mid;l3=list(lo);l3[ax]=mid
        stack.append((childR,eR,dep+1,l3,list(hi)));stack.append((childL,eL,dep+1,list(lo),h2))
        if verbose and n%50000==0: print(" boxes",n,"cert",cert,"stack",len(stack),"t=%.1f"%(time.time()-t0),flush=True)
    if verbose: print("boxes",n,"deferred(skip)",deferred,"certified",cert,"(using exempt layers: %d)"%nex,"failed",len(fail),"time %.1f"%(time.time()-t0))
    return n,cert,fail

# ---------------- exact replay of a recorded tree (Fractions) ----------------
def exact_split(B,ax):
    n=B.shape[ax]-1
    X=np.moveaxis(B,ax,0)
    lb=[X[0]];rb=[X[n]];cur=X
    h=Fraction(1,2)
    for k in range(1,n+1):
        cur=(cur[:-1]+cur[1:])*h
        lb.append(cur[0]);rb.append(cur[-1])
    L=np.moveaxis(np.stack(lb,0),0,ax); R=np.moveaxis(np.stack(rb[::-1],0),0,ax)
    return L,R
def exact_ok(B,lo_pt,hi_pt):
    if any(x<0 for x in B.flat): return False,False
    pos=np.array([[x>0 for x in row] for row in B.reshape(B.shape[0],-1)]).reshape(B.shape)
    opts=[]
    for k in range(B.ndim):
        n=B.shape[k]-1;o=[]
        if lo_pt[k]: o.append(slice(0,1))
        if hi_pt[k]: o.append(slice(n,n+1))
        if not o: o.append(slice(0,n+1))
        opts.append(o)
    for combo in itertools.product(*opts):
        if not pos[combo].any(): return False,False
    return True,any(x==0 for x in B.flat)
def replay_exact(polys,types,tree,verbose=True):
    """Re-verify, in exact rational arithmetic, every leaf of a recorded tree.  Returns (nleaves, nzero_leaves) or raises."""
    nv=len(types)
    it=iter(tree)
    leaves=0;zl=0;nodes=0
    stack=[([p.exact for p in polys],[0.0]*nv,[1.0]*nv,'root')]
    # replay in the same DFS order as recorded: record order is preorder with left child first
    def rec(Bs,lo,hi):
        nonlocal leaves,zl,nodes
        kind,val=next(it); nodes+=1
        lo_b=[not (ty in ('c','o0') and lo[k]==0.0) for k,ty in enumerate(types)]
        hi_b=[not (ty=='c' and hi[k]==1.0) for k,ty in enumerate(types)]
        if kind=='L':
            ok,z=exact_ok(Bs[val],lo_b,hi_b)
            if not ok: raise AssertionError("exact leaf check failed at box %s %s poly %d"%(lo,hi,val))
            leaves+=1; zl+=z; return
        ax=val
        L=[];R=[]
        for B in Bs:
            if B.shape[ax]==1: L.append(B);R.append(B)
            else:
                l,r=exact_split(B,ax); L.append(l);R.append(r)
        mid=(lo[ax]+hi[ax])/2
        h2=list(hi);h2[ax]=mid;l3=list(lo);l3[ax]=mid
        rec(L,list(lo),h2); rec(R,l3,list(hi))
    import sys; sys.setrecursionlimit(10000)
    rec([p.exact for p in polys],[0.0]*nv,[1.0]*nv)
    return leaves,zl,nodes
