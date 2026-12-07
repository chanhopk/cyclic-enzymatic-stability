"""Independent physical mass-action model and exact equilibrium parametrization."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
ENZYME = [4,4,5,5]
KEEP = [0,1,2,6,7,8,9]


def flux_data(h, b, c):
    x = [1/t for t in h] + [1/t for t in c]
    a = [(1+b[i]/c[i])*h[i]*h[ENZYME[i]] for i in range(4)]
    return x,a


def path_parameter(name, s, t, parse):
    if name == 'path_A':
        first = (['20','50',None,'1/50','5','500'], ['1/1000']*4,
                 ['1/2','1000','20','1000'])
        last = (['327/25','3581/100',None,'7/500','371/125','4563/10'],
                ['1/1000']*4, ['313/250','5191/10','146/5','3212/5'])
    elif name == 'region':
        first = (['10','1/100','1','1',None,'1/100'], ['1']*4, ['1','7','7','1'])
        last = (['1021/10','3963/1000000',None,'1727/1000','746/5','2409/100000'],
                ['1839/100','9383/100','2089/100','4357/100000'],
                ['61/25','153/10','1807/100','1'])
    else:
        raise ValueError(name)
    return [[(1-s)*(t if left is None else parse(left)) +
             s*(t if right is None else parse(right))
             for left,right in zip(g0,g1)] for g0,g1 in zip(first,last)]


def jac_from_reactions(x,a,b,c):
    # Binding gradient and the two complex-to-substrate flux gradients.
    j = [[0]*10 for _ in range(10)]
    for i,g in enumerate(ENZYME):
        k = i+6
        for col,d in ((i,a[i]*x[g]),(g,a[i]*x[i]),(k,-b[i])):
            j[i][col] -= d
            j[g][col] -= d
            j[k][col] += d
        j[k][k] -= c[i]
        j[g][k] += c[i]
        j[(i+1)%4][k] += c[i]
    return j


def lift(u):
    return [u[0],u[1],u[2],-sum(u),-u[3]-u[4],-u[5]-u[6],*u[3:]]


def reduce_j(full):
    columns = [lift([int(i==j) for i in range(7)]) for j in range(7)]
    return [[sum(full[i][k]*d for k,d in enumerate(col) if d)
             for col in columns] for i in KEEP]
