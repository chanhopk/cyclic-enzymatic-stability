"""Generate or replay the independent product-simplex Bernstein certificate."""

import argparse
from itertools import combinations, product
import json
from math import comb, floor, prod

from flint import arb, ctx, fmpq, fmpq_mat
import numpy as np

from certificate_checks import ZERO, UNIT, VARS, poly_add, poly_mul, radial_polynomial, scale
from replay import HERE, RADIAL, SPECIES, equilibrium, exact_facets, parameters, rational, read

SCALE = 10**12
FACTORS = [(0, 1, 2, 3), (6, 7, 4), (8, 9, 5)]
CERTIFICATE = HERE/"bernstein_deficit.json"


def chart(p, wall):
    """Map the product of three simplices bijectively onto a physical facet."""
    coordinates = []
    groups = []
    chart = [{} for _ in SPECIES]
    for pool in FACTORS:
        active = [species for species in pool if species != wall]
        independent = [VARS[i] for i in range(len(coordinates),
                                             len(coordinates)+len(active)-1)]
        coordinates.extend(independent)
        groups.append(independent)
        for i, spec in enumerate(active[:-1]):
            chart[spec] = {independent[i]: fmpq(1)}
        chart[active[-1]] = UNIT | {v: fmpq(-1) for v in independent}
    assert len(coordinates) == 6
    free_mass = {ZERO: p.S}
    for pool, amount in zip(FACTORS[1:], p.E):
        for spec in pool:
            chart[spec] = scale(amount, chart[spec])
            if spec >= 6:
                free_mass = poly_add(free_mass, scale(-1, chart[spec]))
    for spec in FACTORS[0]:
        chart[spec] = poly_mul(free_mass, chart[spec])
    return groups, chart


def check_chart(p, wall, groups, polynomials, exact_point):
    physical = list(map(rational, exact_point))
    amounts = [sum(physical[:4]), *p.E]
    coordinates = []
    for pool, group, amount in zip(FACTORS, groups, amounts):
        active = [spec for spec in pool if spec != wall]
        block = [physical[spec]/amount for spec in active[:-1]]
        assert len(block) == len(group) and min(block) >= 0 and sum(block) <= 1
        coordinates.extend(block)
    reconstructed = []
    for polynomial in polynomials:
        reconstructed.append(sum(
            coefficient*prod(x**e for x, e in zip(coordinates, powers))
            for powers, coefficient in polynomial.items()))
    assert reconstructed == physical


def compositions(total, count):
    if count == 1:
        return [(total,)]
    return [(i, *suffix) for i in range(total+1)
            for suffix in compositions(total-i, count-1)]


def falling_factorial(x, n):
    return prod(x-j for j in range(n))


def lower_bernstein(poly, groups):
    """Convert powers to Bernstein coefficients and round each downward."""
    poly = {k: v for k, v in poly.items() if not v.is_zero()}
    indices = [tuple(v.index(1) for v in group) for group in groups]
    powers = {key: [tuple(key[i] for i in group) for group in indices] for key in poly}
    degrees = [max(sum(v[dim]) for v in powers.values()) for dim in range(3)]
    spaces = [compositions(d, len(grp)+1) for d, grp in zip(degrees, groups)]
    factors = []
    for axis, space in enumerate(spaces):
        degree = degrees[axis]
        factor = {}
        distinct = set(v[axis] for v in powers.values())
        for power in distinct:
            factor[power] = [
                fmpq(prod(falling_factorial(k, e) for k, e in zip(alpha, power)),
                     falling_factorial(degree, sum(power))) for alpha in space]
        factors.append(factor)
    shape = tuple(map(len, spaces))
    lower = np.zeros(shape, dtype=np.int64)
    for i, j, k in product(*(range(d) for d in shape)):
        coefficient = arb(0)
        for monomial, coefficient_power in poly.items():
            x, y, z = powers[monomial]
            multiplier = factors[0][x][i] * factors[1][y][j] * factors[2][z][k]
            if multiplier:
                coefficient += coefficient_power * arb(multiplier)
        enclosure = floor(float(coefficient)*SCALE)-1
        assert coefficient > arb(fmpq(enclosure, SCALE))
        lower[i, j, k] = enclosure
    return lower, spaces, degrees


def split_operations(space, degree):
    """Build exact dyadic de Casteljau maps for every simplex edge."""
    index = {a: n for n, a in enumerate(space)}
    operations = {}
    base = 2**degree
    for a, b in combinations(range(len(space[0])), 2):
        children = []
        for split, other in [(a, b), (b, a)]:
            indices = np.zeros((degree+1, len(space)), dtype=np.int64)
            weights = np.zeros_like(indices)
            for row, alpha in enumerate(space):
                for k in range(alpha[split]+1):
                    moved = list(alpha)
                    moved[split] -= k
                    moved[other] += k
                    indices[k, row] = index[tuple(moved)]
                    weights[k, row] = comb(alpha[split], k)*(2**(degree-alpha[split]))
            assert np.all(np.sum(weights, axis=0) == base)
            children.append((indices, weights))
        operations[a, b] = children
    return operations


def subdivide(lower, axis, ops, degree):
    current = np.moveaxis(lower, axis, 0)
    assert int(np.abs(current).max()) < 2**62//(2**degree)
    for indices, weights in ops:
        combined = np.sum(current[indices, :, :]*weights[:, :, None, None], axis=0)
        yield np.moveaxis(combined//(2**degree), 0, axis)


def certificate(lower, spaces, degrees, limit=250000):
    """Search for a tree where every integer Bernstein lower bound is positive."""
    operations = [split_operations(s, d) for s, d in zip(spaces, degrees)]
    identity = [np.eye(len(s[0])) for s in spaces]
    stack = [(lower, identity, [])]
    leaves = []
    branches = []
    processed = 0
    while stack:
        if processed >= limit:
            raise RuntimeError(f"subdivision budget exhausted ({len(leaves)} positive leaves)")
        lower, vertices, address = stack.pop()
        processed += 1
        floor_value = int(lower.min())
        if floor_value > 0:
            leaves.append((address, floor_value))
            continue
        best = None
        for axis, level in enumerate(operations):
            longest = max(np.linalg.norm(vertices[axis][i]-vertices[axis][j]) for i, j in level)
            for (a, b), ops in level.items():
                side = np.linalg.norm(vertices[axis][a]-vertices[axis][b])
                # An edge may be split only if it is at least half as long as
                # the longest edge in this factor.
                if side+1e-15 < longest/2:
                    continue
                children = tuple(subdivide(lower, axis, ops, degrees[axis]))
                worst = min(int(child.min()) for child in children)
                burden = sum(np.count_nonzero(child <= 0) for child in children)
                deficit = sum(int(np.minimum(child, 0).sum()) for child in children)
                score = (deficit, -burden, worst, side)
                if best is None or score > best[0]:
                    best = (score, axis, a, b, children)
        _, axis, a, b, children = best
        if len(address) > 80:
            raise RuntimeError(f"deep branch with lower bound {floor_value/SCALE}")
        branches.append((address, axis, a, b))
        midpoint = (vertices[axis][a]+vertices[axis][b])/2
        for path, replaced in enumerate((a, b)):
            child_vertices = list(vertices)
            child_vertices[axis] = vertices[axis].copy()
            child_vertices[axis][replaced] = midpoint
            stack.append((children[path], child_vertices, address+[path]))
    return branches, leaves


def verify_tree(lower, spaces, degrees, branches, leaves):
    operations = [split_operations(s, d) for s, d in zip(spaces, degrees)]
    branch_map = {tuple(address): (axis, a, b) for address, axis, a, b in branches}
    leaf_map = {tuple(address): bound for address, bound in leaves}
    assert len(branch_map) == len(branches) and len(leaf_map) == len(leaves)
    stack = [(lower, ())]
    while stack:
        coefficients, address = stack.pop()
        if address in leaf_map:
            assert address not in branch_map
            assert leaf_map.pop(address) == int(coefficients.min()) > 0
        else:
            axis, a, b = branch_map.pop(address)
            children = subdivide(coefficients, axis, operations[axis][a, b], degrees[axis])
            stack.extend((child, address+(i,)) for i, child in enumerate(children))
    assert not branch_map and not leaf_map


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()
    ctx.dps = 120
    data = read(RADIAL/"idx40_radial_gas_T1.json")
    p = parameters(data)
    Q = fmpq_mat([[rational(x) for x in row] for row in data["Q_matrix"]])
    xstar, _ = equilibrium(p)
    points = exact_facets(p)
    report = {"scale": SCALE, "facets": {}} if args.regenerate else read(CERTIFICATE)
    assert report["scale"] == SCALE
    entries = report["facets"]
    for wall in range(len(SPECIES)):
        name = SPECIES[wall]
        groups, values = chart(p, wall)
        check_chart(p, wall, groups, values, points[name])
        target = radial_polynomial(p, Q, xstar, values)
        lower, spaces, degrees = lower_bernstein(target, groups)
        if args.regenerate:
            branches, leaves = certificate(lower, spaces, degrees)
            entries[name] = {"branches": branches, "leaves": leaves,
                             "minimum_lower_bound": min(bound for _, bound in leaves)}
        entry = entries[name]
        verify_tree(lower, spaces, degrees, entry["branches"], entry["leaves"])
        assert entry["minimum_lower_bound"] == min(bound for _, bound in entry["leaves"])
        print(name, len(entry["leaves"]), entry["minimum_lower_bound"], flush=True)
    assert set(entries) == set(SPECIES)
    print("Total verified leaves:", sum(len(entry["leaves"]) for entry in entries.values()))
    if args.regenerate:
        CERTIFICATE.write_text(json.dumps(report, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main()
