"""Independent read-only physical and algebraic checks of contiguous block cycles."""

from math import prod

import sympy as sp

Q = sp.Rational
L, K, Y = sp.symbols("lambda k y")


def require(test, message):
    if not test:
        raise ArithmeticError(message)


def physical(blocks, c, b, substrates, enzymes, flux):
    """Build the ambient Jacobian from elementary reaction gradients."""
    n, m = len(c), len(blocks)
    dimension = 2*n+m
    eye = sp.eye(dimension)
    total_rows = sp.zeros(m+1,dimension)
    residual = sp.zeros(dimension,1)
    jac = sp.zeros(dimension)
    for g,block in enumerate(blocks):
        j_e = n+g
        total_rows[1+g,j_e] = 1
        for i in block:
            j_c = n+m+i
            total_rows[0,i] = total_rows[0,j_c] = total_rows[1+g,j_c] = 1
            s,e,complex_at_eq = substrates[i],enzymes[g],flux/c[i]
            association = (1+b[i]/c[i])*flux/(s*e)
            binding = eye[:,j_c]-eye[:,i]-eye[:,j_e]
            catalysis = eye[:,(i+1)%n]+eye[:,j_e]-eye[:,j_c]
            grad_binding = association*e*eye[i,:]+association*s*eye[j_e,:]-b[i]*eye[j_c,:]
            jac += binding*grad_binding + catalysis*c[i]*eye[j_c,:]
            residual += (binding*(association*s*e-b[i]*complex_at_eq)
                         +catalysis*c[i]*complex_at_eq)
    jac = jac.applyfunc(sp.cancel)
    require(residual.applyfunc(sp.cancel)==sp.zeros(dimension,1),"Ambient equilibrium")
    require(total_rows*jac==sp.zeros(m+1,dimension),"Conservation rows annihilate ambient Jacobian")

    # Eliminate the last substrate, whereas the original replay eliminates the first.
    omit = [n-1,*range(n,n+m)]
    keep = [i for i in range(dimension) if i not in omit]
    projection = eye[keep,:]
    omitted = eye[:,omit]
    require(total_rows*omitted==sp.eye(m+1),"Eliminated coordinate basis")
    lift = projection.T-omitted*total_rows*projection.T
    reduced = projection*jac*lift
    require(total_rows*lift==sp.zeros(m+1,2*n-1) and jac*lift==lift*reduced,
            "Alternative stoichiometric chart")
    poly = reduced.charpoly(L).as_poly()
    full = jac.charpoly(L).as_poly()
    require(sp.Poly(full.as_expr()-L**(m+1)*poly.as_expr(),L).is_zero,
            "Full ambient spectrum has exactly the conservation factor times the restriction")
    return poly


def check_transfer(poly, blocks, c, b, substrates, enzymes, flux):
    """Compare local determinant and cofactor, retaining normalization at zero."""
    n = len(c)
    group = {i:g for g,block in enumerate(blocks) for i in block}
    h = [substrates[i]/enzymes[group[i]] for i in range(n)]
    w = [1/c_i for c_i in c]
    r = [(1+b_i/c_i)*flux/s_i for c_i,b_i,s_i in zip(c,b,substrates,strict=True)]
    m = [c_i*r_i for c_i,r_i in zip(c,r,strict=True)]
    ell = [r_i+b_i+c_i for r_i,b_i,c_i in zip(r,b,c,strict=True)]
    passive = [1+(L**2+ell[i]*L)/m[i] for i in range(n)]
    locals_l,locals_n = [],[]
    for block in blocks:
        size = len(block)
        D = sp.diag(*(passive[i] for i in block))
        for j in range(1,size):
            D[j,j-1] = -1
        A = D + L*sp.Matrix([h[i] for i in block])*sp.Matrix([[w[i] for i in block]])
        loc_l = A.det(method="domain-ge")
        loc_n = A.cofactor(0,size-1) if size>1 else Q(1)
        explicit_l = prod(passive[i] for i in block)
        explicit_l += L*sum(h[i]*w[j]*prod(passive[k] for k in block[:a]+block[bidx+1:])
                            for a,i in enumerate(block) for bidx,j in enumerate(block)
                            if a<=bidx)
        explicit_n = 1-L*sum(h[i]*w[j]*prod(passive[k] for k in block[bidx+1:a])
                             for a,i in enumerate(block) for bidx,j in enumerate(block)
                             if bidx<a)
        require(sp.expand(loc_l-explicit_l)==0 and sp.expand(loc_n-explicit_n)==0,
                "Direct local determinants and cofactors match the block formulas")
        locals_l.append(loc_l)
        locals_n.append(loc_n)
    product = prod(m)*(prod(locals_l)-prod(locals_n))
    require(sp.Poly(L*poly.as_expr()-product,L).is_zero, "Normalization of physical polynomial")
    zero = prod(m)*(sum(ell[i]/m[i] for i in range(n))
                    +sum(sum(h[i] for i in block)*sum(w[i] for i in block) for block in blocks))
    require(sp.cancel(poly.TC()-zero)==0,"Constant term through the conservation zero")


def shape_controls():
    for blocks in (((0,1),), ((0,1,2,3,4),), ((4,0),(1,),(2,3)), ((0,),(1,),(2,),(3,))):
        n = sum(map(len,blocks))
        c = [Q(i+2) for i in range(n)]
        b = [Q(i%2) for i in range(n)]
        substrates = [Q(i+1,i+3) for i in range(n)]
        enzymes = [Q(g+2,g+4) for g in range(len(blocks))]
        flux = Q(5,3)
        poly = physical(blocks,c,b,substrates,enzymes,flux)
        check_transfer(poly,blocks,c,b,substrates,enzymes,flux)
    print("One block, singletons, and rotated singleton/doublet blocks passed at flux 5/3.")


def even_odd(p):
    return tuple(sum(value*(-Y)**(power//2) for (power,),value in p.terms() if power%2==parity)
                 for parity in (0,1))


def routh_signs(coefficients, reduce, divide, sign):
    width = (len(coefficients)+1)//2
    previous = coefficients[::2]
    active = coefficients[1::2]+[sp.Integer(0)]*(width-len(coefficients[1::2]))
    signs = [sign(previous[0]),sign(active[0])]
    for _ in range(len(coefficients)-2):
        factor = divide(previous[0],active[0])
        row = [reduce(a-factor*b) for a,b in zip(previous[1:],active[1:],strict=True)]
        row.append(sp.Integer(0))
        signs.append(sign(row[0]))
        previous,active = active,row
    return signs


def crossing():
    delta=Q(1,100)
    blocks=((0,1,2),(3,4))
    c=[Q(1)]*3+[Q(100)]*2
    b=[delta*ci for ci in c]
    substrates=[delta,delta,Q(1),delta**2,delta]
    enzymes=[delta,delta**2/K]
    p=physical(blocks,c,b,substrates,enzymes,Q(1))
    check_transfer(p,blocks,c,b,substrates,enzymes,Q(1))
    p0=sp.Poly(p.as_expr().subs(K,0),L)
    p1=sp.Poly(sp.diff(p.as_expr(),K),L)
    require(sp.Poly(p.as_expr()-p0.as_expr()-K*p1.as_expr(),L).is_zero,"Affine physical parameter")
    R0,I0=even_odd(p0)
    R1,I1=even_odd(p1)
    elim=sp.Poly(R0*I1-R1*I0,Y,domain=sp.QQ).clear_denoms()[1].primitive()[1]
    require(elim.degree()==8 and elim.count_roots(1,2)==1,"Degree-eight isolation")
    factor, = [f for f,m in elim.factor_list()[1] if f.count_roots(1,2)==1 and m==1]
    interval=factor.refine_root(Q(1),Q(2),eps=Q(1,10**43))

    def poly(expr):
        return sp.Poly(expr,Y,domain=sp.QQ).rem(factor)

    def reduce(expr):
        return poly(expr).as_expr()

    def divide(a,b):
        return (poly(a)*poly(b).invert(factor)).rem(factor).as_expr()

    def sign(expr):
        f=poly(expr)
        require(f.count_roots(*interval)==0 and f.eval(sum(interval)/2)!=0,
                "Sign at isolated algebraic root is unresolved")
        return sp.sign(f.eval(sum(interval)/2))

    k=divide(-R0,R1)
    require(reduce(R0+k*R1)==reduce(I0+k*I1)==0,"Exact imaginary equations")
    coefficients=[reduce(value.subs(K,k)) for value in p.all_coeffs()]
    quotient=[]
    for i,value in enumerate(coefficients[:8]):
        quotient.append(value if i<2 else reduce(value-Y*quotient[i-2]))
    require(reduce(coefficients[-2]-Y*quotient[-2])==0
            and reduce(coefficients[-1]-Y*quotient[-1])==0,"Exact complementary division")
    require(routh_signs(quotient,reduce,divide,sign)==[1]*8,"Exact Hurwitz complement")
    vr,vi=(reduce(value.subs(K,k)) for value in even_odd(p.diff()))
    denom=reduce(vr**2+Y*vi**2)
    require(sign(denom)>0,"Simple imaginary root")
    slope=divide(-(R1*vr+Y*I1*vi),denom)
    claimed=(
        (Y,"1.098960786860853","1.098960786860854"),
        (k,"1.417116136504511","1.417116136504512"),
        (slope,"0.175921377963276","0.175921377963277"),
    )
    for value,lo,hi in claimed:
        require(sign(value-Q(lo))==sign(Q(hi)-value)==1,"Exact Sturm certificate of enclosure")
    rational=Q(71,50)
    rates = [(1+b[i]/c[i])/(substrates[i]*enzymes[g])
             for g,block in enumerate(blocks) for i in block]
    totals = [sum(substrates)+sum(1/ci for ci in c),
              *(enzymes[g]+sum(1/c[i] for i in block) for g,block in enumerate(blocks))]
    require([value.subs(K,rational) for value in rates]
            == list(map(Q,(10100,10100,101,143420000,1434200)))
            and [value.subs(K,rational) for value in totals]
            == [Q(40501,10000),Q(301,100),Q(57,2840)],"Explicit rational rates and totals")
    coefficients=[value.subs(K,rational) for value in p.all_coeffs()]
    require(all(value>0 for value in coefficients),"Rational physical coefficients")
    signs=routh_signs(coefficients,lambda x:x,lambda a,b:a/b,sp.sign)
    require(signs==[1]*8+[-1,1],"Rational physical Routh signs")
    axis_parts = even_odd(sp.Poly(p.as_expr().subs(K,rational),L))
    require(sp.Poly(axis_parts[0],Y).gcd(sp.Poly(axis_parts[1],Y)).degree()==0,
            "No imaginary pair at the rational instability witness")
    print("3+2 spectral enclosures, Hurwitz complement, and rational unstable point passed.")
    print("Original eliminant degree:",elim.degree(),"isolating factor degree:",factor.degree())


if __name__=="__main__":
    shape_controls()
    crossing()
