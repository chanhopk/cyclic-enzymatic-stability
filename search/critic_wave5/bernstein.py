"""Independent exact integer replay of the Wave 5A stored subdivision trees."""
from collections import Counter
from fractions import Fraction
from functools import cache
from math import comb, lcm
import json
import re

import numpy as np
import sympy as sp

from model import PROJECT

d,s,t,e,alpha,beta,rho=sp.symbols('d s t e alpha beta rho', real=True)
DATA=PROJECT/'search/finite_R_proof/data'


def polynomials(job,mode):
    u,v=(1,1) if mode=='b0' else (alpha,beta)
    # Work with multiples of rho so the formulas require no variable denominator.
    pr,pi=rho-u*d*s,d+rho*s
    qr,qi=1-v*d*t,d+t
    ar,ai=pr*qr-pi*qi,pr*qi+pi*qr
    br,bi=rho*t+(1+rho)*s-(u+v)*d*s*t,d*(t+s)+(1+rho)*s*t
    eta=e*t
    nr,ni=ar-rho*e*bi,ai+rho*e*br
    D=nr**2+ni**2
    nim=ni+eta*nr
    Zr=-nr+eta*ni
    if job=='K':
        # D/rho^2=|N|^2; Zr/rho and nim/rho are the parts of -(1-i eta)conj(N).
        return {'main':-2*(rho+1)*D*(rho**2*Zr-D)-rho**4*nim**2,
                'inf_ZI':-nim}
    if job=='LKC':
        main=D-rho**4*(1+eta**2)
        return {'main':main,'c0':ar**2+ai**2-rho**4,'inf_Nim':nim,
                **{f'S{k}':eta*main+k*rho**2*nim for k in (1,2,3)}}
    if job=='SC1':
        return {'c1':ai*br-ar*bi}
    raise ValueError(job)


@cache
def affine_transform(n,low,high):
    # First translate powers to the local unit coordinate, then convert to Bernstein.
    delta=high-low
    def element(j,k):
        return sum(Fraction(comb(k,i)*comb(j,i),comb(n,i))*low**(k-i)*delta**i
                   for i in range(min(k,j)+1))
    matrix=[[element(j,k) for k in range(n+1)] for j in range(n+1)]
    scale=lcm(*(x.denominator for row in matrix for x in row))
    return np.array([[int(scale*x) for x in row] for row in matrix],dtype=object)


def initial(expr,names,types,ranges):
    model=sp.Poly(expr,*names,domain=sp.ZZ)
    degrees=model.degree_list()
    tensor=np.zeros(tuple(n+1 for n in degrees),dtype=object)
    for exp,v in model.terms():
        tensor[exp]=int(v)
    for ax,(n,ty,(a,b)) in enumerate(zip(degrees,types,ranges)):
        if n==0:
            continue
        if ty=='c':
            # u^k(1-u)^(n-k) scales the matching Bernstein basis function.
            divisors=[comb(n,k) for k in range(n+1)]
            scale=lcm(*divisors)
            x=np.moveaxis(tensor,ax,0)
            for k,divisor in enumerate(divisors):
                x[k]*=scale//divisor
        else:
            matrix=affine_transform(n,a,b)
            tensor=np.moveaxis(np.tensordot(matrix,tensor,axes=(1,ax)),0,ax)
    return tensor


@cache
def half_matrices(n):
    # Closed binomial convolution for the midpoint restrictions, scaled by 2^n.
    left=[[comb(i,k)*2**(n-i) if k<=i else 0 for k in range(n+1)]
          for i in range(n+1)]
    right=[[comb(n-i,k-i)*2**i if k>=i else 0 for k in range(n+1)]
           for i in range(n+1)]
    return tuple(np.array(x,dtype=object) for x in (left,right))


def replay(filename,job,mode,lo,hi,*,new_upper=None):
    data=json.loads((DATA/filename).read_text())
    assert (job,mode,str(lo),str(hi),'A')==tuple(data[k] for k in ('lemma','mode','rlo','rhi','chart'))
    names=(d,s,t,e,*( () if mode=='b0' else (alpha,beta) ),rho)
    types='cccc'+'u'*(len(names)-4)
    assert list(types)==data['types']
    ranges=[(Fraction(0),Fraction(1))]*(len(names)-1)+[(lo,hi if new_upper is None else new_upper)]
    p=polynomials(job,mode)
    assert list(p)==data['polys']
    tokens=data['tree'].rstrip(',').split(',')
    assert all(re.fullmatch('[SL][0-9]+',token) for token in tokens)
    it=iter(tokens)
    def parse():
        word=next(it)
        idx=int(word[1:])
        if word[0]=='L':
            assert idx<len(p)
            return idx, frozenset({idx})
        assert idx<len(names)
        left,right=parse(),parse()
        return (idx,left,right),left[1]|right[1]
    root=parse()
    assert next(it,None) is None
    count=Counter()
    def visit(node, coeff, low, high):
        action,used=node
        if isinstance(action,int):
            assert (coeff>=0).all()
            # Force an endpoint on every axis where either endpoint belongs to the
            # physical domain. These are the minimal faces that contain domain points.
            from itertools import product
            options=[]
            for n,ty,l,h in zip(coeff.shape,types,low,high):
                ends=[x for x,allowed in ((0,ty!='c' or not l),(n-1,ty!='c' or not h)) if allowed]
                options.append(ends or [slice(None)])
            assert all(np.any(coeff[face]>0) for face in product(*options))
            count[action]+=1
            count['zero']+=int((coeff==0).any())
            return
        ax,left,right=action
        n=coeff.shape[ax]-1
        for side,branch in enumerate((left,right)):
            if current not in branch[1]:
                continue
            if n:
                tensor=np.moveaxis(np.tensordot(half_matrices(n)[side],coeff,axes=(1,ax)),0,ax)
            else:
                tensor=coeff
            after_low=low[:ax]+(low[ax] and side==0,)+low[ax+1:]
            after_high=high[:ax]+(high[ax] and side==1,)+high[ax+1:]
            visit(branch,tensor,after_low,after_high)
    for current,expr in enumerate(p.values()):
        if current not in root[1]:
            continue
        tensor=initial(expr,names,types,ranges)
        assert tuple(x-1 for x in tensor.shape)==tuple(data['degs'][current])
        visit(root,tensor,(True,)*len(names),(True,)*len(names))
    leaves=sum(count[i] for i in range(len(p)))
    assert (len(tokens),leaves)==(data['nodes'],data['leaves'])
    if new_upper is None:
        assert count['zero']==data['zero_leaves']
    print(filename,len(tokens),leaves,count['zero'],dict(zip(p,[count[i] for i in range(len(p))])),flush=True)


if __name__=='__main__':
    for fname,job,mode,a,b in (
        ('K_b0_R1_2.8356.json','K','b0','1','7089/2500'),
        ('LKC_b_R1_2.835.json','LKC','b','1','567/200'),
        ('K_b_R1_2.835.json','K','b','1','567/200'),
        ('SC1_b_rho_1o3_3.json','SC1','b','1/3','3')):
        replay(fname,job,mode,Fraction(a),Fraction(b))
