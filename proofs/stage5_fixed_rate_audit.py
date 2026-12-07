"""Independent alternate-chart audit of the two fixed-rate Hopf points."""

import hashlib
import json
from pathlib import Path

from mpmath import iv
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
TAU = sp.Symbol("t")
KEEP = (1, 2, 3, 6, 7, 8, 9)
ORIGINAL = (0, 1, 2, 6, 7, 8, 9)
ENZYME = (4, 4, 5, 5)
TOTALS = sp.Matrix([[1, 1, 1, 1, 0, 0, 1, 1, 1, 1],
                    [0, 0, 0, 0, 1, 0, 1, 1, 0, 0],
                    [0, 0, 0, 0, 0, 1, 0, 0, 1, 1]])
INJECT = sp.eye(10)[:, (0, 4, 5)]
PROJ = sp.eye(10)[KEEP, :]
LIFT = PROJ.T - INJECT * TOTALS * PROJ.T
CHANGE = LIFT[ORIGINAL, :]
SOURCE_PROJ = sp.eye(10)[ORIGINAL, :]
SOURCE_INJECT = sp.eye(10)[:, (3, 4, 5)]
SOURCE_LIFT = SOURCE_PROJ.T - SOURCE_INJECT * TOTALS * SOURCE_PROJ.T
Q = sp.Rational


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def rational(r):
    n, d = Q(r).as_numer_denom()
    return iv.mpf(int(n)) / iv.mpf(int(d))


def box(endpoints):
    lo, hi = map(rational, endpoints)
    return iv.mpf([lo.a, hi.b])


def interval_field(expr, tau):
    def horner(poly):
        value = iv.mpf(0)
        for c in sp.Poly(poly, TAU).all_coeffs():
            value = value * tau + rational(c)
        return value
    num, den = sp.fraction(sp.cancel(expr))
    return horner(num) / horner(den)


def bounds(text):
    return list(map(Q, text.strip("[]").split(",")))


def inside(value, endpoints):
    lo, hi = map(rational, endpoints)
    return lo.b < value.a and value.b < hi.a


def solve(matrix, vector):
    """Outward interval elimination, requiring each selected pivot to exclude zero."""
    n = len(vector)
    rows = [[matrix[i, j] for j in range(n)] + [vector[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda k: float(abs(rows[k][i]).a))
        require(abs(rows[p][i]).a > 0, "Uncertified elimination pivot")
        rows[p], rows[i] = rows[i], rows[p]
        for k in range(i + 1, n):
            multiple = rows[k][i] / rows[i][i]
            for j in range(i + 1, n + 1):
                rows[k][j] -= multiple * rows[i][j]
    ans = [0] * n
    for i in range(n - 1, -1, -1):
        ans[i] = (rows[i][-1] - sum(rows[i][k] * ans[k] for k in range(i + 1, n))) / rows[i][i]
    return iv.matrix(ans)


def nullvector(matrix, index):
    keep = [i for i in range(matrix.rows) if i != index]
    mini = iv.matrix([[matrix[i, j] for j in keep] for i in keep])
    result = list(solve(mini, [-matrix[i, index] for i in keep]))
    result.insert(index, iv.mpc(1))
    return iv.matrix(result)


def model(name):
    if name == "separation":
        h, c = [10, Q(1, 100), 1, 1, TAU, Q(1, 100)], [1, 7, 7, 1]
    else:
        h, c = [1, 1, 10, Q(1, 10), Q(1, 10), TAU], [20, 1, 1, 20]
    c = list(map(Q, c))
    state = sp.Matrix([1 / Q(h_i) if h_i != TAU else 1 / TAU for h_i in h]
                      + [1 / c_i for c_i in c])
    association = [(1+c[i]) / (c[i]*state[i]*state[e]) for i, e in enumerate(ENZYME)]

    # Assemble the physical vector field from the net binding and catalytic fluxes.
    X = sp.Matrix(sp.symbols("x:10"))
    units = [sp.eye(10)[:, i] for i in range(10)]
    bind = [units[6+i]-units[i]-units[e] for i,e in enumerate(ENZYME)]
    rhs = sp.zeros(10, 1)
    for i, e in enumerate(ENZYME):
        catalytic = units[(i+1) % 4]+units[e]-units[6+i]
        rhs += bind[i]*(association[i]*X[i]*X[e]-X[6+i])+catalytic*c[i]*X[6+i]
    point = dict(zip(X, state, strict=True))
    require(rhs.subs(point, simultaneous=True).applyfunc(sp.cancel) == sp.zeros(10,1),
            "Equilibrium residual")
    full_jac = rhs.jacobian(X).subs(point, simultaneous=True).applyfunc(sp.cancel)
    require(TOTALS*full_jac == sp.zeros(3,10), "Conservation of the physical field")
    return state, association, c, sp.Matrix.hstack(*bind), full_jac


def audit(name, worker):
    source = worker["source"]
    raw = (ROOT / source["path"]).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == source["sha256"], "Source snapshot mismatch")
    row = json.loads(raw)
    for key in source["keys"]:
        row = row[key]
    factor = sp.Poly(row["primitive_h6_factor"], TAU)
    isolator = tuple(map(Q, row["isolating_interval"]))
    require(factor.is_irreducible and factor.count_roots(*isolator) == 1, "Source root isolation")
    tau = box(factor.refine_root(*isolator, eps=Q(1,10**110)))

    state, a, c, bind, full = model(name)
    for key, actual in (("state_at_crossing", list(state)), ("association_rates_frozen", a),
                        ("catalytic_rates_frozen", c), ("dissociation_rates_frozen", [1]*4),
                        ("totals_at_crossing_S_K_F", list(TOTALS*state))):
        require(len(worker[key]) == len(actual) and all(
            sp.cancel(x-sp.sympify(y)) == 0 for x,y in zip(actual, worker[key], strict=True)),
            f"Frozen {key} mismatch")
    endpoint = row["rational_unstable_endpoint"]
    t_end = Q(endpoint["t"])
    require([x.subs(TAU, t_end) for x in state] == list(map(Q, endpoint["state"])),
            "Source endpoint state")
    require([x.subs(TAU, t_end) for x in a] == list(map(Q, endpoint["a"])),
            "Source endpoint rates")

    jac = PROJ*full*LIFT
    require(full*LIFT == LIFT*jac, "Alternate chart invariance")
    poly = jac.charpoly()
    coeff = poly.all_coeffs()
    def minor(n):
        return sp.Matrix(n, n, lambda i,j: coeff[2*j-i+1] if 0 <= 2*j-i+1 <= 7 else 0).det()
    H = [minor(j) for j in range(1, 7)]
    require(H[5].subs(TAU, t_end) == Q(endpoint["h6"]), "Source endpoint H6")
    require(sp.Poly(H[5], TAU).rem(factor).is_zero, "Source H6 factor")
    w2 = sp.cancel(coeff[7]*H[3]/H[4])
    even = -coeff[1]*w2**3+coeff[3]*w2**2-coeff[5]*w2+coeff[7]
    odd = -w2**3+coeff[2]*w2**2-coeff[4]*w2+coeff[6]
    for value in (even, odd):
        num, den = sp.fraction(sp.cancel(value))
        require(sp.Poly(num, TAU).rem(factor).is_zero, "Imaginary-root remainder")
        require(sp.Poly(den, TAU).gcd(factor).degree() == 0, "Frequency denominator")
    evaluate = lambda value: interval_field(value, tau)
    for value in coeff + H[:5]:
        require(evaluate(value).a > 0, "Lower coefficient/minor sign")
    omega = iv.sqrt(evaluate(w2))
    require(inside(omega, bounds(row["omega_interval"])), "Original frequency enclosure")

    def numeric(mat):
        return iv.matrix([[evaluate(mat[i,j]) for j in range(mat.cols)] for i in range(mat.rows)])

    jfull = numeric(full)
    J, U, L = numeric(jac), numeric(PROJ*bind), numeric(LIFT)
    rates = [evaluate(value) for value in a]
    W, inject = numeric(TOTALS), numeric(INJECT)
    critical = iv.mpc(0, omega)
    critical_matrix = J - critical * iv.eye(7)
    for index in range(7):
        try:
            q = nullvector(critical_matrix, index)
            ell = nullvector(critical_matrix.T, index)
            break
        except ArithmeticError:
            continue
    else:
        raise ArithmeticError("No invertible principal puncture")
    inner = (ell.T*q)[0]
    require(abs(inner).a > 0, "Left/right pairing")
    require(TOTALS*INJECT == sp.eye(3) and TOTALS*LIFT == sp.zeros(3,7)
            and PROJ*LIFT == sp.eye(7), "Total directions")
    require(CHANGE.det() != 0 and SOURCE_LIFT*CHANGE == LIFT, "Physical chart conjugacy")

    def hessian_full_args(v, w):
        return U * iv.matrix([rates[i]*(v[i]*w[e]+w[i]*v[e]) for i,e in enumerate(ENZYME)])

    for j, total in enumerate(("S_tot", "K_tot", "F_tot")):
        ref = worker["total_directions"][total]
        force = inject[:, j]
        tangent = force - L*solve(J, numeric(PROJ)*jfull*force)
        unit = iv.eye(3)[:, j]
        require(all(0 in item for item in W*tangent-unit), "Physical total tangent")
        require(all(0 in item for item in jfull*tangent), "Steady-state tangent residual")
        fluxes = [rational(c[i])*tangent[6+i] for i in range(4)]
        require(all(inside(flux, ref["flux_derivative_enclosure"]) for flux in fluxes),
                "Worker flux derivative enclosure")
        slope = ((ell.T*hessian_full_args(tangent,L*q))[0]/inner).real
        require(inside(slope, ref["certified_real_eigenvalue_derivative_enclosure"]),
                "Worker transversality enclosure")
        require(ref["unstable_and_local_attracting_cycle_side"] ==
                ("greater" if slope.a > 0 else "less"), "Unstable side")
        print(f"{name}, {total}: {rounded(slope, 22)}")

    qbar = iv.matrix([iv.mpc(v.real, -v.imag) for v in q])
    bilinear = lambda v,w: hessian_full_args(L*v,L*w)
    h11 = solve(J, bilinear(q,qbar))
    h20 = solve(2*critical*iv.eye(7)-J, bilinear(q,q))
    cubic = bilinear(qbar,h20)-2*bilinear(q,h11)
    norm_squared = sum(abs(entry)**2 for entry in numeric(CHANGE)*q)
    lyapunov = ((ell.T*cubic)[0]/inner).real / (2*omega*norm_squared)
    require(inside(lyapunov, bounds(row["l1_interval"])), "Original pointwise l1 enclosure")
    print(f"{name}, l1 (source chart normalization): {rounded(lyapunov, 37)}")


def rounded(value, digits):
    # Convert binary endpoints to exact rationals for outward decimal rounding.
    def endpoint(mp_tuple):
        sign, mantissa, exponent, _ = mp_tuple
        return (-1)**sign * sp.Integer(mantissa) * sp.Integer(2)**exponent
    lo, hi = map(endpoint, value._mpi_)
    scale = sp.Integer(10)**digits
    def decimal(integer):
        integer = int(integer)
        whole, fractional = divmod(abs(integer), int(scale))
        return f"{'-' if integer < 0 else ''}{whole}.{fractional:0{digits}d}"
    return f"[{decimal(sp.floor(scale*lo))}, {decimal(sp.ceiling(scale*hi))}]"


if __name__ == "__main__":
    iv.dps = 120
    worker = json.loads((ROOT / "experiments/runs/fixed-rate-total-crossing/manifest.json").read_text())
    for name in ("separation", "parity"):
        audit(name, worker["summary"]["results"][name])
    print("PASS: both points, all six slopes, and both source-normalized l1 enclosures match.")
