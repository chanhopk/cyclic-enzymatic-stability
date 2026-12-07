"""Independent replay format for the missing leaf and Farkas payloads.

The producer summaries do not contain the inputs for either checker.
"""

from flint import arb, arb_mat, fmpq, fmpq_mat

from replay import GROUP, SPECIES, as_arb, full_rhs, jacobian, minors, rational, totals


def poly_add(a, b):
    result = dict(a)
    for powers, coefficient in b.items():
        result[powers] = result.get(powers, 0) + coefficient
    return result


def poly_mul(a, b):
    result = {}
    for u, left in a.items():
        for v, right in b.items():
            k = tuple(x+y for x, y in zip(u, v))
            result[k] = result.get(k, 0) + left*right
    return result


def scale(k, polynomial):
    return {powers: k*coefficient for powers, coefficient in polynomial.items()}


def to_arb(polynomial):
    return {powers: arb(coefficient) for powers, coefficient in polynomial.items()}


ZERO = (0,)*6
UNIT = {ZERO: fmpq(1)}
VARS = [tuple(int(i == j) for j in range(6)) for i in range(6)]
RED = (0, 1, 2, 6, 7, 8, 9)


def facet_chart(p, wall):
    """Use the seven physical coordinates in RED, dropping one via the wall."""
    d = 7
    affine = [None]*10
    for j, species in enumerate(RED):
        affine[species] = [fmpq(0)] + [fmpq(int(j == k)) for k in range(d)]
    affine[3] = [p.S] + [fmpq(-1)]*d
    affine[4] = [p.E[0], 0, 0, 0, -1, -1, 0, 0]
    affine[5] = [p.E[1], 0, 0, 0, 0, 0, -1, -1]
    affine = [list(map(fmpq, row)) for row in affine]
    cut = affine[wall]
    pivot = next(j for j in range(1, d+1) if cut[j] != 0)
    remaining = [j for j in range(1, d+1) if j != pivot]
    bounds = (p.S, p.S, p.S, p.E[0], p.E[0], p.E[1], p.E[1])
    positive_generators = []
    for row in affine:
        constant = row[0]-row[pivot]*cut[0]/cut[pivot]
        coeffs = [(row[j]-row[pivot]*cut[j]/cut[pivot])*bounds[j-1] for j in remaining]
        positive_generators.append(dict(zip([ZERO, *VARS], [constant, *coeffs])))
    assert all(x == 0 for x in positive_generators[wall].values())
    chart_variables = [SPECIES[RED[j-1]] for j in remaining]
    return chart_variables, positive_generators


def radial_polynomial(p, Q, xstar, chart):
    """Compute the negative boundary derivative by full physical reaction fluxes."""
    p = as_arb(p)
    P = [to_arb(g) for g in chart]
    net_binding = [
        poly_add(scale(p.a[i], poly_mul(P[i], P[4+g])), scale(-p.b[i], P[6+i]))
        for i, g in enumerate(GROUP)
    ]
    cat = [scale(p.c[i], P[6+i]) for i in range(4)]
    field = ([poly_add(cat[i-1], scale(-1, net_binding[i])) for i in range(4)]
             + [poly_add(net_binding[i], scale(-1, cat[i])) for i in range(4)])
    r = [poly_add(P[i], {ZERO: -xstar[i]}) for i in RED]
    f = [field[i] for i in (0, 1, 2, 4, 5, 6, 7)]
    result = {}
    for i in range(7):
        for j in range(7):
            result = poly_add(result, scale(-2*arb(Q[i, j]), poly_mul(r[i], f[j])))
    return result


def linear_form(coeffs):
    if len(coeffs) != 7:
        raise ValueError("a chart linear form requires one constant and six coefficients")
    return dict(zip([ZERO, *VARS], map(rational, coeffs)))


def verify_gram(entry):
    basis = [tuple(exponent) for exponent in entry["basis"]]
    if not all(len(e) == 6 and all(isinstance(j, int) and j >= 0 for j in e) for e in basis):
        raise ValueError("invalid monomial basis")
    matrix = fmpq_mat([[rational(x) for x in row] for row in entry["matrix"]])
    if matrix.nrows() != len(basis) or matrix != matrix.transpose() or not basis:
        raise ValueError("Gram must be nonempty, symmetric and sized to the basis")
    ball_matrix = arb_mat(len(basis), len(basis),
                          [arb(matrix[i, j]) for i in range(len(basis))
                           for j in range(len(basis))])
    if not all(d > 0 for d in minors(ball_matrix)):
        raise ValueError("Gram positive definiteness unproved")
    gram = {}
    for i, u in enumerate(basis):
        for j, v in enumerate(basis):
            k = tuple(a+b for a, b in zip(u, v))
            gram[k] = gram.get(k, fmpq(0)) + matrix[i, j]
    return gram


def generator_product(generators, indices):
    result = UNIT
    for i in indices:
        if not isinstance(i, int) or not 0 <= i < len(generators):
            raise ValueError("invalid inequality generator index")
        result = poly_mul(result, generators[i])
    return result


def verify_leaf(target, generators, leaf):
    """Validate Gram signs, coefficient residual and strict slack on the box."""
    eps = rational(leaf["slack"])
    if eps <= 0:
        raise ValueError("positive slack required")
    certified = {ZERO: eps}
    for entry in leaf["grams"]:
        gram = verify_gram(entry)
        term = poly_mul(gram, generator_product(generators, entry["generators"]))
        certified = poly_add(certified, term)
    for entry in leaf["handelman"]:
        multiplier = rational(entry["multiplier"])
        if multiplier < 0:
            raise ValueError("negative Handelman multiplier")
        term = scale(multiplier, generator_product(generators, entry["generators"]))
        certified = poly_add(certified, term)
    if any(sum(k) > 4 and coefficient != 0 for k, coefficient in certified.items()):
        raise ValueError("certificate exceeds degree four")
    residual = poly_add(target, scale(-1, to_arb(certified)))
    residual_bound = sum(abs(c) for c in residual.values())
    margin = arb(eps)-residual_bound
    if not margin > 0:
        raise ValueError("coefficient residual may exhaust the slack")
    return margin


def verify_slabs(target, generators, tree):
    if "split" not in tree:
        return [verify_leaf(target, generators, tree)]
    split = tree["split"]
    form = linear_form(split["form"])
    lo, hi = map(rational, split["bounds"])
    if lo > hi or len(split["children"]) != 3:
        raise ValueError("slabs require ordered bounds and three children")
    lower = poly_add(form, {ZERO: -lo})
    upper = poly_add(form, {ZERO: -hi})
    # Form <= lo, lo <= form <= hi, and form >= hi. Endpoints are included.
    slabs = [[scale(-1, lower)], [lower, scale(-1, upper)], [upper]]
    return [margin
            for walls, child in zip(slabs, split["children"])
            for margin in verify_slabs(target, generators+walls, child)]


def verify_all_facets(p, Q, xstar, payload, expected_leaves):
    if set(payload) != set(SPECIES):
        raise ValueError("exactly ten distinct physical facets are required")
    result = {}
    for i, wall in enumerate(SPECIES):
        names, chart = facet_chart(p, i)
        entry = payload[wall]
        if entry["unit_box_coordinates"] != names:
            raise ValueError(f"coordinate order mismatch on {wall}")
        target = radial_polynomial(p, Q, xstar, chart)
        assert all(sum(powers) <= 3 for powers in target)
        box = [{ZERO: fmpq(1), powers: fmpq(-1)} for powers in VARS]
        result[wall] = verify_slabs(target, chart+box, entry["tree"])
    if sum(map(len, result.values())) != expected_leaves:
        raise ValueError("wrong number of replayed leaves")
    return result


def verify_farkas(p, xstar, payload, use_arb=False):
    """Rebuild the moment matrix from physical points and reduced directions."""
    Matrix = arb_mat if use_arb else fmpq_mat
    convert = arb if use_arb else lambda x: x
    def column(values):
        return Matrix(7, 1, list(map(convert, values)))

    J = jacobian(xstar, as_arb(p) if use_arb else p, matrix=Matrix)
    result = Matrix(7, 7)
    for term in payload["equilibrium_cuts"]:
        q = rational(term["weight"])
        if q < 0 or len(term["direction"]) != 7:
            raise ValueError("invalid equilibrium cut")
        w = column(list(map(rational, term["direction"])))
        velocity = J*w
        result += (velocity*w.transpose()+w*velocity.transpose())*convert(q)
    for term in payload["boundary_cuts"]:
        q = rational(term["weight"])
        v = list(map(rational, term["point"]))
        if (q < 0 or len(v) != 10 or min(v) != 0 or totals(v) != (p.S, *p.E)):
            raise ValueError("invalid boundary cut")
        direction = column([convert(v[i])-xstar[i] for i in RED])
        velocity = column([full_rhs(v, p)[i] for i in RED])
        result += (velocity*direction.transpose()+direction*velocity.transpose())*convert(q)
    principal_minors = minors(result)
    if not all(d > 0 for d in principal_minors):
        raise ValueError("dual matrix positive definiteness unproved")
    return principal_minors


def verify_controls(p, Q, exact_points):
    """Exercise coefficient checks, negative controls and exact physical chart lifts."""
    from replay import equilibrium

    xstar, _ = equilibrium(p)
    for i, wall in enumerate(SPECIES):
        names, chart = facet_chart(p, i)
        x = list(map(rational, exact_points[wall]))
        coordinate_bounds = {name: p.S if name.startswith("S") else p.E[GROUP[int(name[1])-1]]
                             for name in names}
        y = [x[SPECIES.index(name)]/coordinate_bounds[name] for name in names]
        assert all(0 <= t <= 1 for t in y)
        assert [g[ZERO]+sum(g[v]*t for v, t in zip(VARS, y)) for g in chart] == x
        polynomial = radial_polynomial(p, Q, xstar, chart)
        expansion = arb(0)
        for powers, coefficient in polynomial.items():
            monomial = fmpq(1)
            for coord, power in zip(y, powers):
                monomial *= coord**power
            expansion += coefficient*arb(monomial)
        f = full_rhs(x, p)
        direct = sum(-2*(arb(x[i])-xstar[i])*arb(Q[a,b]*f[j])
                     for a, i in enumerate(RED) for b, j in enumerate(RED))
        assert expansion.overlaps(direct)

    leaf = {"slack": "1", "grams": [
        {"basis": [ZERO, VARS[0]], "matrix": [["1", "0"], ["0", "1"]],
         "generators": []}],
        "handelman": [{"multiplier": "1", "generators": [0, 1]}]}
    generators = [{VARS[0]: fmpq(1)}, {ZERO: fmpq(1), VARS[0]: fmpq(-1)}]
    # 1 + (1 + y^2) + y(1-y) = 2+y.
    target = {ZERO: arb(2), VARS[0]: arb(1)}
    split = {"form": ["0", "1", "0", "0", "0", "0", "0"],
             "bounds": ["1/3", "2/3"], "children": [leaf]*3}
    assert len(verify_slabs(target, generators, {"split": split})) == 3

    def reject(thunk):
        try:
            thunk()
        except ValueError:
            return
        raise AssertionError("negative control was accepted")

    reject(lambda: verify_leaf({ZERO: arb(0)}, generators, leaf))
    reject(lambda: verify_slabs(target, generators, {"split": dict(split, children=[leaf]*2)}))
    indefinite = dict(leaf["grams"][0], matrix=[["1", "0"], ["0", "-1"]])
    reject(lambda: verify_leaf(target, generators, dict(leaf, grams=[indefinite])))
    reject(lambda: verify_leaf(target, generators, dict(leaf, handelman=[
        {"multiplier": "-1", "generators": [0, 1]}])))
    # A rational point from another wall with only the substrate mass changed.
    point = list(map(rational, exact_points["F"]))
    point[0] += 1
    bad_point = list(map(str, point))
    reject(lambda: verify_farkas(p, xstar, {
        "equilibrium_cuts": [], "boundary_cuts": [{"point": bad_point, "weight": "1"}]
    }, use_arb=True))
    reject(lambda: verify_farkas(p, xstar, {
        "equilibrium_cuts": [], "boundary_cuts": [{"point": exact_points["F"], "weight": "1"}]
    }, use_arb=True))
    return "chart round trips on ten facets, synthetic leaf/tree accepted, six negatives rejected"
