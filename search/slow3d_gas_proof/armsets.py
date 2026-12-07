"""Product-set (arm-decoupled) criterion for constant weights W (dual L1 on hyperplane).
All 9 pair conditions are linear in alpha for constant W and separable: form_i(alpha;W)=A_i(a_K;W)+B_i(a_F;W).
Arm sets: K-arm: (K,lam), F-arm: (F,mu), ignoring the S-coupling except the necessary bound U_arm<=S."""
import numpy as np, itertools
from scipy.optimize import linprog

def arm_alphas(c_a,c_b,Kd_a,Kd_b,Et,E,lam):
    """returns (alpha_a, alpha_a', alpha_b, alpha_b') for arm with enzyme E free, complex split lam (C_a=lam*(Et-E))."""
    phi_a=E/(Kd_a+E); phi_b=E/(Kd_b+E)
    Ca=lam*(Et-E); Cb=(1-lam)*(Et-E)
    th_a=Ca*Kd_a/(E*(Kd_a+E)); th_b=Cb*Kd_b/(E*(Kd_b+E))
    D=1+th_a+th_b
    return (c_a*phi_a*(1+th_b)/D, c_a*th_a*phi_b/D, c_b*phi_b*(1+th_a)/D, c_b*th_b*phi_a/D)

def forms_matrix():
    """9 linear forms f_i(alpha;W)= sum_{k} coef[i][k][j] ... return array T[i, j(alpha idx 0..7), w(0..3)] with f_i = sum T[i,j,w]*alpha_j*W_w.
    alpha order: a1,a1p,a2,a2p,a3,a3p,a4,a4p."""
    import sympy as sp
    a=sp.symbols('a1 a1p a2 a2p a3 a3p a4 a4p',positive=True); W=sp.symbols('W1:5',positive=True)
    a1,a1p,a2,a2p,a3,a3p,a4,a4p=a; W1,W2,W3,W4=W
    X=a1+a1p+a2+a3+a3p+a4; Xd=[a1+a1p,a2,a3+a3p,a4]
    def L(p,q,q0pq,q0qp): return (X-Xd[p]+q0pq)*W[p]+(X-Xd[q]+q0qp)*W[q]
    forms=[L(0,1,-(a2+a2p),-a1p)-W4*(a1+a2p),
           L(0,3,0,-a1)-W2*(a1p+a4p)-W3*(a4+a4p),
           L(1,2,-a3,0)-W1*(a2+a2p)-W4*(a2p+a3p),
           L(1,3,a4p,a2p)-W1*(a2+a2p)-W3*(a4+a4p),
           L(2,3,-(a4+a4p),-a3p)-W2*(a3+a4p)]
    l13=L(0,2,0,0)
    for s1 in (1,-1):
        for s2 in (1,-1): forms.append(l13-W2*s1*(a3-a1p)-W4*s2*(a3p-a1))
    T=np.zeros((len(forms),8,4))
    for i,f in enumerate(forms):
        f=sp.expand(f)
        for j,aj in enumerate(a):
            for w,Ww in enumerate(W):
                T[i,j,w]=float(f.coeff(aj,1).coeff(Ww,1))
    return T
T9=forms_matrix()
KIDX=[0,1,2,3]; FIDX=[4,5,6,7]

def arm_grid(c_a,c_b,Kd_a,Kd_b,Et,S,nK=60,nl=25):
    Kd_min=min(Kd_a,Kd_b); Kmin=Et/(1+S/Kd_min)
    Ks=np.exp(np.linspace(np.log(Kmin),np.log(Et*(1-1e-9)),nK)); Ks=np.append(Ks,Et)
    lams=np.unique(np.concatenate([[0,1],np.linspace(0,1,nl),1-np.logspace(-6,-1,8),np.logspace(-6,-1,8)]))
    pts=[]
    for E in Ks:
        for l in lams:
            # necessary: arm substrate U_a+U_b <= S
            U=(Et-E)*(l*(1+Kd_a/E)+(1-l)*(1+Kd_b/E))
            if U<=S*(1+1e-12): pts.append(arm_alphas(c_a,c_b,Kd_a,Kd_b,Et,E,l))
    return np.array(pts)

def product_LP(m,S=None,nK=60,nl=25):
    S=m.S if S is None else S
    PK=arm_grid(m.c[0],m.c[1],m.Kd[0],m.Kd[1],m.Kt,S,nK,nl)
    PF=arm_grid(m.c[2],m.c[3],m.Kd[2],m.Kd[3],m.Ft,S,nK,nl)
    # variables: W(4), u(9), v(9), t ; maximize t
    nv=4+9+9+1; A=[];b=[]
    def coefW(i,alpha8,idx):
        row=np.zeros(4)
        for j in idx: row+=T9[i,j,:]*alpha8[j]
        return row
    for i in range(9):
        for al in PK:
            a8=np.zeros(8); a8[:4]=al
            r=np.zeros(nv); r[:4]=-coefW(i,a8,KIDX); r[4+i]=1.0   # u_i - A_i(W) <= 0
            A.append(r); b.append(0)
        for al in PF:
            a8=np.zeros(8); a8[4:]=al
            r=np.zeros(nv); r[:4]=-coefW(i,a8,FIDX); r[13+i]=1.0
            A.append(r); b.append(0)
        r=np.zeros(nv); r[4+i]=-1; r[13+i]=-1; r[-1]=1.0   # t - u - v <= 0
        A.append(r); b.append(0)
    bounds=[(1e-4,1.0)]*4+[(None,None)]*18+[(None,None)]
    res=linprog(np.r_[np.zeros(22),-1.0],A_ub=np.array(A),b_ub=b,bounds=bounds,method='highs')
    return res.x[-1],res.x[:4],PK,PF
