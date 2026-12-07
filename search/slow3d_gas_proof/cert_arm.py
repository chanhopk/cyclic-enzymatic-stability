"""T1: rigorous (arb ball arithmetic) certificate that constant-weight dual-L1 contraction holds on the whole closed simplex
for a given rational parameter set, via the arm-decoupled criterion (see STAGE5_SLOW3D_GAS_PROOF.md section 4).
Usage as module: certify_instance(params, W) -> dict."""
import sys, json, heapq, time
import numpy as np
from fractions import Fraction
from flint import arb, fmpq, ctx
sys.path.insert(0,'.')
from armsets import T9, arm_grid, arm_alphas
ctx.prec=96
def q(x): 
    x=Fraction(x); return fmpq(x.numerator,x.denominator)
def ab(x): return arb(x)   # fmpq -> arb exact
def ivl(lo,hi): return ab(lo).union(ab(hi))

def kappa(Wq):
    """kappa[i][j] = sum_w T9[i,j,w]*W_w  (exact rationals as fmpq), i=0..8, j=0..7"""
    return [[sum(fmpq(int(round(T9[i,j,w])))*Wq[w] for w in range(4)) for j in range(8)] for i in range(9)]

class Arm:
    def __init__(self,c_a,c_b,Kd_a,Kd_b,Et,S,offset):
        self.c_a,self.c_b,self.Kd_a,self.Kd_b,self.Et,self.S=c_a,c_b,Kd_a,Kd_b,Et,S
        self.off=offset
        Kdmin=min(Kd_a,Kd_b)
        self.Kmin=Et/(1+S/Kdmin)      # rigorous lower bound for free enzyme
    def alphas(self,E,lam):
        Kd_a,Kd_b=ab(self.Kd_a),ab(self.Kd_b)
        phi_a=E/(Kd_a+E); phi_b=E/(Kd_b+E)
        Et=ab(self.Et); Ca=lam*(Et-E); Cb=(1-lam)*(Et-E)
        th_a=Ca*Kd_a/(E*(Kd_a+E)); th_b=Cb*Kd_b/(E*(Kd_b+E))
        D=1+th_a+th_b
        ca,cb=ab(self.c_a),ab(self.c_b)
        return (ca*phi_a*(1+th_b)/D, ca*th_a*phi_b/D, cb*phi_b*(1+th_a)/D, cb*th_b*phi_a/D)
    def Ulow(self,Elo,Ehi,llo,lhi):
        """rigorous lower bound on arm substrate U_a+U_b over box (as arb)"""
        E=ivl(Elo,Ehi); lam=ivl(llo,lhi); Et=ab(self.Et)
        U=(Et-E)*(lam*(1+ab(self.Kd_a)/E)+(1-lam)*(1+ab(self.Kd_b)/E))
        return U
    def form_lower(self,kap_row,box):
        Elo,Ehi,llo,lhi=box
        E=ivl(Elo,Ehi); lam=ivl(llo,lhi)
        al=self.alphas(E,lam)
        f=sum((ab(kap_row[self.off+j])*al[j] for j in range(4)),arb(0))
        return f

def lower_bound(arm,kap_row,target,max_boxes=200000):
    """B&B: prove  form >= target  on all arm states (box list); returns (ok, nboxes, worst_lower_seen)"""
    boxes=[(arm.Kmin,arm.Et,fmpq(0),fmpq(1))]
    n=0; worst=None
    while boxes:
        box=boxes.pop()
        n+=1
        if n>max_boxes: return False,n,worst
        Elo,Ehi,llo,lhi=box
        # skip impossible boxes (arm substrate rigorously > S)
        U=arm.Ulow(Elo,Ehi,llo,lhi)
        if (U.lower()>ab(arm.S)) : continue
        f=arm.form_lower(kap_row,box)
        lo=f.lower()
        if lo>=ab(target) or (lo>ab(target)): continue
        # not certified: split
        wE=(Ehi-Elo)/Ehi; wl=(lhi-llo)
        if wE>=wl:
            mid=q(Fraction(float(Elo)*float(Ehi))**0.5) if False else None
            m=fmpq(int(round(((float(Elo)*float(Ehi))**0.5)*2**60)),2**60)
            if not (Elo<m<Ehi): m=(Elo+Ehi)/2
            boxes.append((Elo,m,llo,lhi)); boxes.append((m,Ehi,llo,lhi))
        else:
            m=(llo+lhi)/2
            boxes.append((Elo,Ehi,llo,m)); boxes.append((Elo,Ehi,m,lhi))
        if (Ehi-Elo)<=fmpq(1,10**12)*Ehi and (lhi-llo)<=fmpq(1,10**12):
            return False,n,float(lo.mid())
    return True,n,None

def certify_instance(P,Wq,verbose=False,max_boxes=150000):
    """P: dict of Fractions c(4),Kd(4),Kt,Ft,S; Wq: list of 4 fmpq weights."""
    c=[q(x) for x in P['c']]; Kd=[q(x) for x in P['Kd']]; Kt=q(P['Kt']); Ft=q(P['Ft']); S=q(P['S'])
    kap=kappa(Wq)
    armK=Arm(c[0],c[1],Kd[0],Kd[1],Kt,S,0); armF=Arm(c[2],c[3],Kd[2],Kd[3],Ft,S,4)
    # float grid estimates of arm infima for target splitting
    Wf=np.array([float(w) for w in Wq])
    cf=[float(x) for x in c]; Kdf=[float(x) for x in Kd]
    PK=arm_grid(cf[0],cf[1],Kdf[0],Kdf[1],float(Kt),float(S),80,30); PF=arm_grid(cf[2],cf[3],Kdf[2],Kdf[3],float(Ft),float(S),80,30)
    out=[]; ok_all=True
    for i in range(9):
        kf=np.array([[float(kap[i][j]) for j in range(8)]])
        mK=float((PK@kf[0][:4]).min()); mF=float((PF@kf[0][4:]).min())
        margin=mK+mF
        rec=dict(form=i,mK_grid=mK,mF_grid=mF,margin_grid=margin)
        if margin<=0:
            rec['status']='FAIL_GRID'; ok_all=False; out.append(rec); continue
        g=Fraction(margin/3).limit_denominator(10**12)
        tK=q(Fraction(mK).limit_denominator(10**12)-g); tF=q(Fraction(mF).limit_denominator(10**12)-g)
        okK,nK,wK=lower_bound(armK,kap[i],tK,max_boxes); okF,nF,wF=lower_bound(armF,kap[i],tF,max_boxes)
        rec.update(okK=okK,okF=okF,boxesK=nK,boxesF=nF,targetK=float(tK),targetF=float(tF),certified_margin=float(tK+tF))
        rec['status']='CERT' if (okK and okF) else 'FAIL_BNB'
        if not (okK and okF): ok_all=False
        out.append(rec)
        if verbose: print(rec,flush=True)
    return dict(ok=ok_all,forms=out)
