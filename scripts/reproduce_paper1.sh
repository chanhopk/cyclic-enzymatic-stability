#!/usr/bin/env bash
# Replay the frozen Paper 1 certificates in standalone mode (set PYTHON=/path/to/python3 if needed).
set -euo pipefail

full=0
list_checks=0
case "${1:-}" in
  --full) full=1; shift ;;
  --list-checks) list_checks=1; shift ;;
  --help|-h)
    cat <<'HELP'
Usage: scripts/reproduce_paper1.sh [--full | --list-checks]
Runs the headline certificate checks and selected numerical controls.
--full also runs the exploratory single-arm threshold and persistence probes.
--list-checks prints the default inventory. Logs and a manifest are stored in
a fresh temporary directory. The command returns nonzero on any failed check.
HELP
    exit 0 ;;
esac
if (( $# )); then
  printf 'Usage: %s [--full | --list-checks]\n' "$0" >&2
  exit 2
fi

project_dir="$(cd -- "$(dirname -- "$0")/.." && pwd)"
project="${project_dir##*/}"
PYTHON="${PYTHON:-python3}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}" PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE CHART OUT REPLAYTREE SKIP
cd -- "$project_dir"

search="$project_dir/search"
proofs="$project_dir/proofs"
ring="$search/universal_ring"
critic="$search/critic_wave9_10"
cross="$search/critic_wave10br_11d"
finite="$search/finite_R_proof"
lemma_f="$search/lemma_f_proof"
slow="$search/slow3d_gas_proof"
probe="$search/slow3d_gas_critic_and_probe"
radial="$search/radial_lyapunov"

SECONDS=0
TIMEFORMAT='%3R'
count=0
failed=0
if (( ! list_checks )); then
  out="$(mktemp -d "${TMPDIR:-/tmp}/paper1-replay.XXXXXXXX")"
  printf 'Paper 1 replay logs: %s\n' "$out"
fi

py() {
  "$PYTHON" -B -u "$@"
}

py_manifest() {
  PYTHONPATH="$project_dir${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -B -u "$@"
}

check() {
  local name="$1" code=0 elapsed
  shift
  if (( list_checks )); then
    printf '%s\n' "$name"
    return
  fi
  count=$((count + 1))
  printf 'RUN  %s\n' "$name"
  { time "$@" >"$out/$name.log" 2>&1; } 2>"$out/$name.time" || code=$?
  read -r elapsed <"$out/$name.time"
  printf '%s\t%s\t%s\n' "$name" "$code" "$elapsed" >>"$out/results.tsv"
  if (( code == 0 )); then
    printf 'PASS %-39s %8ss\n' "$name" "$elapsed"
  else
    failed=$((failed + 1))
    printf 'FAIL %-39s %8ss  (exit %d)\n' "$name" "$elapsed" "$code"
    tail -n 16 "$out/$name.log" >&2
  fi
}

factorization() {
  py - "$ring" <<'PY'
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
sys.path.insert(0, str(folder))
import verify_factorization as verify

reference = json.loads((folder / "data/factorization_verification.json").read_text())
verify.verify_arc_closed_forms()
for expected in reference["rings"]:
    result = verify.verify_ring_factorization(tuple(expected["partition"]))
    for field in ("dim", "identity_zero", "a_const_monomials_rq"):
        if result[field] != expected[field] or not result["identity_zero"]:
            raise ValueError(f"Ring factorization differs for {expected}")
PY
}
check T2-ring-factorization factorization

ordered_law() {
  py - "$ring" <<'PY'
import json
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from prove_k1_k2_and_slow import certify_k1_and_k2, verify_slow_factorization

actual = [certify_k1_and_k2(), verify_slow_factorization()]
reference = json.loads((Path(sys.argv[1]) / "data/k1_k2_and_slow_T2.json").read_text())
for result, name in zip(actual, ("k1_k2", "slow_factorization")):
    if name == "slow_factorization":
        for reports in (result, reference[name]):
            for row in reports:
                row.pop("elapsed_s")
    if json.loads(json.dumps(result)) != reference[name]:
        raise ValueError(f"{name} differs from frozen evidence")
PY
}
check T2-ordered-two-step-law ordered_law

architectural_witnesses() {
  py - "$critic" <<'PY'
from fractions import Fraction as F
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
sys.path.insert(0, str(folder))
from c3_boundaries import (routh_report, witness_32, witness_33, witness_abab,
                          abab_factorization_symbolic, slow_222_routh,
                          arb_eig, rational_J_from_params)
from ringlib import Ring, arcs_to_g
from c2_arcs_and_slow import k3_witness

def read(name):
    return json.loads((folder / "data" / name).read_text())

def verify(test, description):
    if not test:
        raise ValueError(description)
    print(description)

def rates(row):
    return [list(map(F, row[key])) for key in ("a", "b", "c")]

frozen = read("c3_boundaries.json")
for label, replay in (("B_32", witness_32), ("B_33", witness_33), ("B_abab", witness_abab)):
    result = replay()
    verify(result["sign_changes"] == 2 if label != "B_abab" else result["eq_c1_lt_c3"]["sign_changes"] == 2, label)
verify(json.loads(json.dumps(abab_factorization_symbolic())) == frozen["abab_symbolic"],
       "Noncontiguous determinant obstruction")
verify(k3_witness()["equals_claimed"], "Exact three-step arm modulus failure")
row = read("c3b_abab_and_32fix.json")
offeq = row["own_offeq_witness"]
a, b, c = rates(offeq)
x = list(map(F, offeq["S"])) + [F(1)]*4 + list(map(F, offeq["E"]))
R = Ring([0, 1, 0, 1])
verify(min(x + a + b + c) > 0 and c[0] > c[2] and c[1] > c[3] and any(R.f(x, a, b, c)),
       "Ordered positive off-equilibrium A-B-A-B state")
verify(routh_report(R, x, a, b, c)[0]["sign_changes"] == 2, "Repaired A-B-A-B Routh count")
verify(sum(z.real > 0 and not z.imag.contains(0) for z in arb_eig(R.Jred(x, a, b, c))) == 2,
       "Repaired A-B-A-B complex RHP pair")
for pattern, item in (((3, 2), row["fix_32"]), ((3, 3), frozen["C_hopf_33"])):
    a, b, c = rates(item)
    E = list(map(F, item.get("E", ["1", "1"])))
    R = Ring(arcs_to_g(pattern))
    J, x = rational_J_from_params(R, a, b, c, F(100 if pattern == (3, 3) else 1), E)
    verify(min(b) > 0 and routh_report(R, x, a, b, c)[0]["sign_changes"] == 2,
           f"Reversible ordering witness {pattern}: two RHP roots")
    verify(sum(z.real > 0 and not z.imag.contains(0) for z in arb_eig(J)) == 2,
           f"Reversible ordering witness {pattern}: complex pair")
for key in ("D_slow222_mine_half_2_2", "D_slow222_given_8_25"):
    row = frozen[key]
    other_arm = ("1/10000000", "999999/1000000", "1/1000000", "10000", "3200")
    arms = row.get("arms", [("999999/1000000", "1/1000000", "1/1000000", "10000", "1"),
                            other_arm, other_arm])
    result = slow_222_routh([list(map(F, arm)) for arm in arms], list(map(F, row["rhos"])), key)
    verify(result["n_rhp"] == 2 and F(result["prod_rho"]) > 1 and result["signs"] == row["signs"],
           f"{key}: Routh {result['signs']}, ratio product {result['prod_rho']}")
PY
}
check T2-T1-architecture-witnesses architectural_witnesses

ordered_32_hopf() {
  py_manifest - "$proofs/algebraic" "$project_dir" <<'PY'
import json
from pathlib import Path
import sys

alg_dir, proj_dir = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(alg_dir))
import contiguous_cycle_replay as cyc
import contiguous_criticality_replay as crit

cyc.controls()
actual_cross = cyc.crossing()
frozen_cross = json.loads((proj_dir / "experiments/runs/contiguous_cycle_3plus2/manifest.json").read_text())["summary"]
if actual_cross != frozen_cross:
    raise ValueError("Ordered (3,2) Hopf crossing summary differs from frozen manifest")

crit.PROJECT = proj_dir
actual_crit = crit.compute()
frozen_crit = json.loads((proj_dir / "experiments/runs/contiguous_cycle_criticality/manifest.json").read_text())["summary"]
for field in ("physical_chart", "eigenvector_convention", "omega", "k", "slope",
              "physical_l1", "pairing_modulus", "eigenvector_puncture_one_based"):
    if actual_crit[field] != frozen_crit[field]:
        raise ValueError(f"Ordered (3,2) Hopf criticality field {field} differs from frozen manifest")
print("3+2 Hopf crossing & criticality PASS:", actual_crit["k"], actual_crit["omega"], actual_crit["physical_l1"])
PY
  py "$proofs/bifurcation/stage5_contiguous_cycle_critic_replay.py"
}
check T2-T1-ordered-32-Hopf-criticality ordered_32_hopf

four_roots() {
  py - "$ring" "$critic" <<'PY'
import json
from pathlib import Path
import sys
import mpmath as mp

sys.path.insert(0, sys.argv[2])
from ringlib import Ring, arcs_to_g, equilibrium_from_flux

data = json.loads((Path(sys.argv[1]) / "data/extra_probes.json").read_text(), parse_float=str)
row = data["rhp_21_222"]["222_4cpx"]
mp.mp.dps = 80
a, b, c, e = (list(map(mp.mpf, row[key])) for key in ("a", "b", "c", "E"))
R = Ring(arcs_to_g((2, 2, 2)))
x = equilibrium_from_flux(R, a, b, c, mp.mpf(1), e)
roots = mp.eig(mp.matrix(R.Jred(x, a, b, c)), left=False, right=False)
rhp = [z for z in roots if z.real > 0]
if len(rhp) != row["rhp_count"] or any(abs(z.imag) < mp.mpf("1e-20") for z in rhp):
    raise ValueError("Expected four complex RHP roots")
if not all(c[i] < c[i+1] for i in (0, 2, 4)) or any(b):
    raise ValueError("Expected unordered catalytic rates on all three arcs")
for z in rhp:
    print(mp.nstr(z, 24))
PY
}
check T0-full-ring-four-complex-roots four_roots

kinase_bernstein() {
  py - "$search/critic_wave5" <<'PY'
from fractions import Fraction as F
import sys

sys.path.insert(0, sys.argv[1])
from bernstein import replay
import arm_identity

arm_identity.run()
for job, mode, cutoff in (("K", "b", "2.835"), ("K", "b0", "2.8356"), ("LKC", "b", "2.835")):
    replay(f"{job}_{mode}_R1_{cutoff}.json", job, mode, F(1), F(cutoff))
replay("LKC_b_R1_2.835.json", "LKC", "b", F(1), F("2.835"), new_upper=F("2.8356"))
replay("SC1_b_rho_1o3_3.json", "SC1", "b", F(1, 3), F(3))
PY
}
check T2-finite-ratio-kinase-and-SOS kinase_bernstein
check T2-finite-ratio-phosphatase py "$lemma_f/prove_lemma_f.py" replay b 1/3 1
check T2-finite-ratio-phosphatase-bzero py "$lemma_f/prove_lemma_f.py" replay b0 1/3 1

threshold_controls() {
  py "$lemma_f/negctl_lemma_f.py"
}
check T2-T0-finite-ratio-negative-controls threshold_controls

detachment() {
  py_manifest - "$proofs/algebraic" "$search/finite_R_detachment/data/minpoly_Rdet.json" <<'PY'
import json
from pathlib import Path
import sys
import sympy as sp

sys.path.insert(0, sys.argv[1])
from replay_mixed_boundary import restricted_detachment
frozen = json.loads(Path(sys.argv[2]).read_text())
result = restricted_detachment()
R, a = sp.symbols("R a")
poly = sp.Poly.from_list(list(map(sp.Integer, frozen["coefficients_descending"])), R)
rec = sp.Poly(sp.sympify(result["reciprocal_minimal_polynomial"]), a)
lo, hi = map(sp.Rational, frozen["isolator"])
rlo, rhi = map(sp.Rational, result["rho_K_isolator"])
if not (poly.degree() == result["degree"] == 35 and poly.is_irreducible
        and poly.count_roots(lo, hi) == 1 and max(lo, rlo) < min(hi, rhi)
        and poly.monic() == sp.Poly.from_list(rec.all_coeffs()[::-1], R).monic()):
    raise ValueError("Restricted algebraic contact differs from frozen data")
print(frozen["R_det_decimal"])
PY
}
check T2-restricted-detachment detachment

reversible_hopf() {
  py - "$finite" <<'PY'
from fractions import Fraction
import json
from pathlib import Path
import sys

import sympy as sp

folder = Path(sys.argv[1])
sys.path.insert(0, str(folder.parent / "numerical"))
from certify_hopf import certify, iv

iv.dps = 90
paths = sorted((folder / "data").glob("revwit_R*.json"))
if len(paths) != 6:
    raise ValueError("Expected all six reversible witnesses")
for file in paths:
    row = json.loads(file.read_text())
    b, c = [list(map(sp.Rational, row[key])) for key in ("b", "c")]
    h = list(map(sp.Rational, row["h"][:-1]))
    R, r = map(sp.Rational, (row["R"], row["r"]))
    if min(b+c+h) <= 0 or c[0]/c[1] != R or c[2]/c[3] != r or R*r <= 1:
        raise ValueError(f"Invalid physical rates: {file}")
    result = certify(lambda T: (h + [T], b, c), tuple(map(sp.Rational, row["bracket"])))
    for key in ("isolating_interval", "primitive_h6_factor",
                "omega_interval", "l1_interval", "transversality_interval"):
        if result[key] != row[key]:
            raise ValueError(f"{file.name}: {key} differs")
    print(file.name, "R =", R, "l1 interval", result["l1_interval"])
PY
}
check T2-T1-six-reversible-Hopf reversible_hopf

mixed_bounds() {
  py_manifest - "$proofs/algebraic" <<'PY'
import json
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from replay_mixed_boundary import exact_gain_bounds
frozen = json.loads((Path(sys.argv[1]) / "MIXED_BOUNDARY_CERTIFICATES.json").read_text())
result = exact_gain_bounds()
for key in ("uniform_mixed_exclusion", "eventual_mixed_exclusion"):
    if result[key] != frozen["exact_gain_bounds"][key]:
        raise ValueError(key)
print(result)
PY
}
check T2-mixed-quadrant-exclusions mixed_bounds
first_order() {
  py "$proofs/bifurcation/stage5_first_order_critic_replay.py" || return "$?"
  py_manifest - "$proofs/algebraic" "$project_dir/experiments/runs/first_order_boundary/manifest.json" <<'PY'
import json
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from first_order_boundary_replay import check_chart, contact_and_coefficient

check_chart()
actual = contact_and_coefficient()
if actual != json.loads(Path(sys.argv[2]).read_text())["summary"]:
    raise ValueError("First-order enclosures differ from frozen manifest")
print(actual)
PY
}
check T2-first-order-spectral-envelope first_order
check T2-T1-asymptotic-completeness py "$proofs/algebraic/stage5_asymptotic_replay.py"

half_polytope() {
  py - "$critic" <<'PY'
from fractions import Fraction as F
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
sys.path.insert(0, str(folder))
from c6_gas_certs import R, leading_minors_pos, neg_lyap, vertices_shifted

row = json.loads((folder / "data/c6_gas_certs.json").read_text())["halfpoly_subrich"]
Q = [list(map(F, values)) for values in row["Q"]]
x = list(map(F, row["x_star"]))
a = b = [F(1)]*4
c = [F(2), F(1), F(3), F(1)]
totals = list(map(F, row["totals"]))
vertices = vertices_shifted(totals[0], totals[1:])
if (R.totals(x) != totals or any(R.f(x, a, b, c)) or len(vertices) != row["n_vertices_P"]
        or not all(leading_minors_pos(Q)[:2])):
    raise ValueError("Invalid substrate-rich equilibrium, metric, or vertex count")
for v in vertices:
    w = [(vi+xi)/2 for vi, xi in zip(v, x)]
    if min(w) <= 0 or not all(leading_minors_pos(neg_lyap(Q, R.Jred(w, a, b, c)))[:2]):
        raise ValueError("Half-polytope vertex LMI failed")
print(f"{len(vertices)} substrate-rich half-polytope vertices verified exactly")
PY
}
check T2-half-polytope-quadratic-GES half_polytope

radial_identities() {
  py - "$radial" "$search/midpoint_contraction" "$out" <<'PY'
from pathlib import Path
import sys

for path in sys.argv[1:3]:
    sys.path.insert(0, path)
import verify_radial_and_no_common_Q_T2 as radial
import verify_analytic_gas_T2 as midpoint
radial.OUT_DIR = Path(sys.argv[3])
radial.main()
midpoint.verify_markov_dirichlet_T2()
PY
}
check T2-radial-and-no-common-quadratic radial_identities

cross_replay() {
  py - "$cross" "$out" <<'PY'
import json
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
import replay
from flint import arb, fmpq

reference = replay.read(replay.HERE / "replay_results.json")
# The prior driver writes one JSON relative to HERE. Its inputs are absolute
# paths computed at import. Send that derived report to scratch.
replay.HERE = Path(sys.argv[2])
replay.main()
actual = replay.read(replay.HERE / "replay_results.json")
switch = actual["switching_original_and_exact_repair"][1]
if not switch["exact_points_in_common_class"] or switch["repaired_real_root_rounded_outward"] != (
        reference["switching_original_and_exact_repair"][1]["repaired_real_root_rounded_outward"]
):
    raise ValueError("Repaired switching class or radius changed")
if not arb(switch["spectral_radius_Arb"]) > 1:
    raise ValueError("Switching instability failed")
equilibrium = actual["radial_GAS_partial_checks"]["equilibrium_full_species_order_Arb"]
for point in switch["points_full_species_order"]:
    if not any(2*arb(fmpq(coordinate)) < arb(center) for coordinate, center in zip(point, equilibrium)):
        raise ValueError("Expected repaired switching points outside the half-polytope")
if actual["Farkas_partial_checks"].keys() != reference["Farkas_partial_checks"].keys():
    raise ValueError("Missing Farkas checks")
for name, result in actual["arc_Radau_T0"]["results"].items():
    ratio = result["ratio"]
    if ratio <= 1 or abs(ratio - reference["arc_Radau_T0"]["results"][name]["ratio"]) > 1e-7:
        raise ValueError(f"Pulse replay differs for {name}")
print("Repaired class, radial local signs, dual obstructions and T0 pulse controls verified")
PY
}
check T2-T1-T0-switching-radial-duals-pulses cross_replay
check T2-T1-idx40-ten-facet-Bernstein py "$cross/bernstein.py"

entropy_obstruction() {
  py "$search/critic_wave6/t2_gw_obstruction.py" "$out/entropy-obstruction.json"
}
check T2-diagonal-entropy-Farkas entropy_obstruction
check T2-slow-compound-identities py "$probe/part1_critic_t2.py"
check T2-slow-asymmetric-weight-identities py "$probe/probe1_exact_bounds.py"

# Calculations that write relative to the working directory use a scratch data folder.
entropy_identity() (
  cd -- "$out"
  mkdir -p data
  py "$search/single_arc_dissipativity/t6_entropic_identity_T2.py"
)
check T2-equal-Kd-entropy-identity entropy_identity

slow_coverage() {
  py - "$slow" "$probe" <<'PY'
from collections import Counter
from fractions import Fraction as F
import ast
import inspect
import json
import math
from pathlib import Path
import sys

base, probe = map(Path, sys.argv[1:])
sys.path[:0] = [str(base), str(probe)]
from probe1_coverage_check import r_11rr_general_explicit_check
from cert_arm import certify_instance, q
import certify_coupled_sK_t1 as sliced
from flint import arb
import numpy as np

rows = json.loads((base / "data/instances_cert.json").read_text())
coupled = json.loads((probe / "probe2_sK_t1.json").read_text())
by_label = {row["label"]: row for row in rows}
if len(rows) != len(by_label) or len(rows) != 200:
    raise ValueError("Expected 200 distinct slow-limit benchmarks")

# Reuse the published sufficient-condition formula and its finite weight
# grid. Evaluate the formula on exact rationals, including each grid trial.
class RationalArithmetic(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == "float":
            return node.args[0]
        return node

    def visit_Constant(self, node):
        if type(node.value) is float:
            return ast.Call(ast.Name("Fraction", ast.Load()), [ast.Constant(str(node.value))], [])
        return node

class WeightGrid:
    @staticmethod
    def logspace(start, stop, count):
        return [F(str(x)) for x in np.logspace(start, stop, count)]

tree = ast.parse(inspect.getsource(r_11rr_general_explicit_check))
namespace = {"Fraction": F, "np": WeightGrid()}
exec(compile(ast.fix_missing_locations(RationalArithmetic().visit(tree)), "<exact weight check>", "exec"), namespace)
sufficient = namespace["r_11rr_general_explicit_check"]
exact = Counter("weak" if row["label"].startswith("weak") else "general"
                for row in rows if sufficient(row["params"]))
if exact != {"weak": 87, "general": 14}:
    raise ValueError(f"Exact sufficient-condition coverage changed: {exact}")
print(f"T2 sufficient-condition count: {sum(exact.values())}/{len(rows)} {dict(exact)}")

base_pass = set()
for row in rows:
    if row["status"] != "CERTIFIED_T1":
        continue
    weights = list(map(q, row["W"]))
    result = certify_instance(row["params"], weights, max_boxes=60000)
    if min(weights) <= 0 or not result["ok"] or not all(x["certified_margin"] > 0 for x in result["forms"]):
        raise ValueError(f"Arm-decoupled interval check failed for {row['label']}")
    base_pass.add(row["label"])
if len(base_pass) != 170 or len([x for x in base_pass if x.startswith("weak")]) != 100:
    raise ValueError("Arm-decoupled count changed")
print(f"T1 arm-decoupled count: {len(base_pass)}/{len(rows)}")

def enzyme_endpoint_ranges(substrate_lo, substrate_hi, kd_a, kd_b, enzyme_total):
    # The extremizing allocation uses one substrate. Solve its scalar
    # conservation equation with outward-rounded root endpoints.
    def free_enzyme(substrate, kd):
        linear = substrate + kd - enzyme_total
        return ((linear**2 + 4*kd*enzyme_total).sqrt() - linear) / 2

    lo = free_enzyme(substrate_hi, min(kd_a.lower(), kd_b.lower())).lower()
    hi = free_enzyme(substrate_lo, max(kd_a.upper(), kd_b.upper())).upper()
    if not 0 < lo <= hi:
        raise ValueError("Invalid free-enzyme enclosure")
    return lo, hi

evaluate_box = sliced.eval_arm_box_AB

def outward_box(*args, **kwargs):
    bounds = evaluate_box(*args, **kwargs)
    if bounds == "DISJOINT":
        return bounds
    if any(not x.is_finite() for x in bounds):
        raise ValueError("Nonfinite coupled-arm enclosure")
    # The frozen subdivision loop converts endpoints to binary64. Enclose
    # both conversions before the loop takes minima and tests their signs.
    return [arb(math.nextafter(float(x.lower()), -math.inf)).union(
                arb(math.nextafter(float(x.upper()), math.inf))) for x in bounds]

sliced.arm_E_range_for_Usum = enzyme_endpoint_ranges
sliced.eval_arm_box_AB = outward_box

new = set()
for row in coupled:
    if not row["ok_arb"]:
        continue
    label = row["label"]
    weights = list(map(F, row["W"]))
    # The legacy certifier accepts float weights but rationalizes them before
    # evaluating any form. Verify that the round-trip gives the frozen weights.
    if min(weights) <= 0 or any(F(float(w)).limit_denominator(10000) != w for w in weights):
        raise ValueError(f"Invalid frozen weight for {label}")
    ok, bound, _ = sliced.certify_sK_sliced(by_label[label]["params"], list(map(float, weights)), max_slices=64)
    if label in base_pass or label in new or row["status"] != by_label[label]["status"] or not ok or not bound > 0:
        raise ValueError(f"Coupled interval check failed for {label}")
    new.add(label)
if len(new) != 15 or any(x.startswith("weak") for x in new):
    raise ValueError("Coupled count changed")
print(f"T1 coupled additions: {len(new)}. Total: {len(base_pass | new)}/{len(rows)}")
PY
}
check T2-T1-slow-benchmark-coverage slow_coverage

exploratory() {
  py - "$critic" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from c8_slow222_threshold_and_persistence import persistence_runs, threshold_probe
print(threshold_probe())
print(persistence_runs())
PY
}
if (( full )); then
  check T0-single-arm-threshold-and-persistence exploratory
fi
check values-export py "$project_dir/scripts/export_paper1_values.py" --check

if (( list_checks )); then
  exit 0
fi

py_manifest - "$out" "$project_dir" "$SECONDS" <<'PY'
from pathlib import Path
import sys
from lab_utils import write_manifest

output, project, seconds = sys.argv[1:]
out, project = Path(output), Path(project)
checks = {}
for line in (out / "results.tsv").read_text().splitlines():
    name, code, elapsed = line.split("\t")
    checks[name] = {"exit_code": int(code), "wall_seconds": float(elapsed)}
folders = ("universal_ring", "critic_wave9_10", "critic_wave10br_11d",
           "finite_R_proof", "finite_R_detachment", "lemma_f_proof",
           "radial_lyapunov", "midpoint_contraction", "slow3d_gas_proof",
           "critic_wave5", "critic_wave6", "quadrant_gas_proof",
           "slow3d_gas_critic_and_probe", "single_arc_dissipativity")
inputs = [project / "scripts/reproduce_paper1.sh", project / "scripts/export_paper1_values.py",
          project / "paper1/generated/values.tex",
          project / "proofs/algebraic/MIXED_BOUNDARY_CERTIFICATES.json",
          project / "experiments/runs/contiguous_cycle_3plus2/manifest.json",
          project / "experiments/runs/contiguous_cycle_criticality/manifest.json",
          project / "experiments/runs/first_order_boundary/manifest.json",
          project / "paper1/generated/archive_constants.json"]
for folder in folders:
    inputs.extend(sorted((project / "search" / folder).rglob("*.json")))
write_manifest(
    out, project=project.name, track="paper1-replay", command="scripts/reproduce_paper1.sh",
    question="Do the frozen Paper 1 certificates and diagnostics replay for Stage 6?",
    inputs=[path for path in inputs if path.is_file()], seed=None,
    summary={"wall_seconds": int(seconds), "checks": checks},
)
PY

printf '\nPaper 1 replay: %d/%d passed in %ss. Logs: %s\n' "$((count-failed))" "$count" "$SECONDS" "$out"
(( failed == 0 ))
