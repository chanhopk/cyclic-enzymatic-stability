# Spectral Stability and Nonlinear Stability Certificates for Cyclic Enzymatic Reaction Networks

**Author:** Chan Ho Park (Department of Chemistry, Sejong University · ORCID [0009-0008-9127-6243](https://orcid.org/0009-0008-9127-6243) · `chanho@sju.ac.kr`)  
**Version:** `1.0.0` · **License:** [MIT](LICENSE)  
**Preprint (all versions):** [10.5281/zenodo.24916703](https://doi.org/10.5281/zenodo.24916703) (`v1.0.0`: [10.5281/zenodo.24916704](https://doi.org/10.5281/zenodo.24916704))  
**Software archive (all versions):** [10.5281/zenodo.24916701](https://doi.org/10.5281/zenodo.24916701) (`v1.0.0`: [10.5281/zenodo.24916702](https://doi.org/10.5281/zenodo.24916702))  
**Companion study preprint:** [10.5281/zenodo.24894029](https://doi.org/10.5281/zenodo.24894029)

This standalone verification archive reproduces all **24 verification checks** (exact and validated certificates plus selected numerical controls), all **424 exported LaTeX macros** ([`paper1/generated/values.tex`](paper1/generated/values.tex)), and all **four manuscript figures** for *Spectral Stability and Nonlinear Stability Certificates for Cyclic Enzymatic Reaction Networks* (`v1.0.0`), without external workspace dependencies.

## Quick Start

```bash
pip install -r requirements.txt
# or, to pin the exact tested versions:
pip install -r requirements-lock.txt

# List all 24 default certificate checks
bash scripts/reproduce_paper1.sh --list-checks

# Run all 24 checks in a clean environment (logs & manifest go to mktemp -d; zero tree mutations)
env -u PYTHONPATH OPENBLAS_NUM_THREADS=2 bash scripts/reproduce_paper1.sh

# Optionally specify a Python interpreter explicitly
PYTHON=/path/to/python3 bash scripts/reproduce_paper1.sh

# Include the exploratory numerical single-arm threshold & persistence probe (25 checks total)
bash scripts/reproduce_paper1.sh --full

# Verify deterministic byte-for-byte regeneration of all 424 manuscript macros
env -u PYTHONPATH python3 -B scripts/export_paper1_values.py --check

# Rebuild all four figures (Fig. 1 needs Tectonic; Figs. 2-4 need Matplotlib only)
python3 paper1/make_figures.py
python3 paper1/make_figures.py --matplotlib-only
```

## Requirements

- **Python 3** (tested with 3.13.15) with the packages in [`requirements.txt`](requirements.txt): `python-flint`, `mpmath`, `sympy`, `numpy`, `scipy`, and `matplotlib`. The exact tested versions are in [`REPLAY_ENV.txt`](REPLAY_ENV.txt) and are pinned with `==` in [`requirements-lock.txt`](requirements-lock.txt).
- **`python-flint` is required.** The Arb ball-arithmetic interval checks (`T2-T1-architecture-witnesses`, `T2-T1-T0-switching-radial-duals-pulses`, `T2-T1-slow-benchmark-coverage`, and others) import `flint` directly, so they fail without it.
- `matplotlib` is needed only for the figures. No check in `scripts/reproduce_paper1.sh` imports it.
- Optional: [Tectonic](https://tectonic-typesetting.github.io) to compile the Fig. 1 TikZ source, and `pdftoppm` (Poppler) for its PNG preview. The tested Tectonic version is in [`REPLAY_ENV.txt`](REPLAY_ENV.txt).

## Recorded Clean-Room Benchmarks

- [`REPLAY_RESULTS_PYTHON.tsv`](REPLAY_RESULTS_PYTHON.tsv): Per-check exit codes and wall-clock timings from a clean-room single-pass execution of the unpacked ZIP archive (`24/24 PASS`, zero tree mutations).
- [`REPLAY_ENV.txt`](REPLAY_ENV.txt): Exact Python, package (`python-flint`, `mpmath`, `sympy`, `numpy`, `scipy`, `matplotlib`), and Tectonic versions from the clean-room runs.

## Inventory of the 24 Certificate Checks

| # | Check Name | Method | Scope & Primary Implementation |
|---:|---|---|---|
| 1 | `T2-ring-factorization` | Exact | Closed-form arc polynomials and universal off-equilibrium ring transfer factorization across 10 ring architectures up to 11D ([`search/universal_ring/verify_factorization.py`](search/universal_ring/verify_factorization.py)) |
| 2 | `T2-ordered-two-step-law` | Exact | $k=1,2$ single-arc Hurwitz + strict passivity ($\omega$-discriminant step) and exact slow-limit transfer factorization ([`search/universal_ring/prove_k1_k2_and_slow.py`](search/universal_ring/prove_k1_k2_and_slow.py)) |
| 3 | `T2-T1-architecture-witnesses` | Exact + Arb | Sharp architectural boundaries: $(3,2)$, $(3,3)$, noncontiguous $A\text{-}B\text{-}A\text{-}B$ coupling, $k=3$ modulus witness, slow $(2,2,2)$ Routh & Arb RHP pairs ([`search/critic_wave9_10/c3_boundaries.py`](search/critic_wave9_10/c3_boundaries.py)) |
| 4 | `T2-T1-ordered-32-Hopf-criticality` | Exact + Arb | **Prop. 4.3 (Three-step witnesses), ordered $(3,2)$ Hopf.** Exact degree-8 frequency eliminant, Sturm isolation of $y_*\in(1,2)$, positive crossing $k_*$ with a positive Hurwitz complement, and 120-digit `mpmath.iv` enclosures of $\omega$, the crossing slope, and the first Lyapunov coefficient $\ell_1<0$ in the physical chart, all compared against the frozen manifests; then an independent replay ([`proofs/algebraic/contiguous_cycle_replay.py`](proofs/algebraic/contiguous_cycle_replay.py), [`proofs/algebraic/contiguous_criticality_replay.py`](proofs/algebraic/contiguous_criticality_replay.py), [`proofs/bifurcation/stage5_contiguous_cycle_critic_replay.py`](proofs/bifurcation/stage5_contiguous_cycle_critic_replay.py), [`experiments/runs/contiguous_cycle_3plus2/manifest.json`](experiments/runs/contiguous_cycle_3plus2/manifest.json), [`experiments/runs/contiguous_cycle_criticality/manifest.json`](experiments/runs/contiguous_cycle_criticality/manifest.json)) |
| 5 | `T0-full-ring-four-complex-roots` | Numerical | Unordered $(2,2,2)$ full 11D ring equilibrium with four complex RHP eigenvalues ([`search/universal_ring/data/extra_probes.json`](search/universal_ring/data/extra_probes.json)) |
| 6 | `T2-finite-ratio-kinase-and-SOS` | Exact | Exact integer Bernstein subdivision trees for $R_*$, $R_{**}$, and kinase/SOS bounds ([`search/critic_wave5/bernstein.py`](search/critic_wave5/bernstein.py), [`search/critic_wave5/arm_identity.py`](search/critic_wave5/arm_identity.py)) |
| 7 | `T2-finite-ratio-phosphatase` | Exact | Exact Bernstein replay of Lemma F for $b_i \ge 0$, $r \in [1/3, 1]$ ([`search/lemma_f_proof/prove_lemma_f.py`](search/lemma_f_proof/prove_lemma_f.py)) |
| 8 | `T2-finite-ratio-phosphatase-bzero` | Exact | Exact Bernstein replay of Lemma F for irreversible $b_i = 0$, $r \in [1/3, 1]$ ([`search/lemma_f_proof/prove_lemma_f.py`](search/lemma_f_proof/prove_lemma_f.py)) |
| 9 | `T2-T0-finite-ratio-negative-controls` | Exact + Num | Sharpness and necessity controls for Lemma F ([`search/lemma_f_proof/negctl_lemma_f.py`](search/lemma_f_proof/negctl_lemma_f.py)) |
| 10 | `T2-restricted-detachment` | Exact | Degree-35 irreducible minimal polynomial and Sturm isolation of $R_{\det}$ ([`proofs/algebraic/replay_mixed_boundary.py`](proofs/algebraic/replay_mixed_boundary.py), [`search/finite_R_detachment/data/minpoly_Rdet.json`](search/finite_R_detachment/data/minpoly_Rdet.json)) |
| 11 | `T2-T1-six-reversible-Hopf` | Exact + Arb | Exact $H_6$ factorization, Sturm isolation, and 90-digit `mpmath.iv` enclosures ($\omega$, $\Re\lambda' > 0$, $\ell_1 < 0$) for witnesses `H1`–`H6` ([`search/numerical/certify_hopf.py`](search/numerical/certify_hopf.py)) |
| 12 | `T2-mixed-quadrant-exclusions` | Exact | Uniform and eventual mixed-quadrant gain exclusions ([`proofs/algebraic/replay_mixed_boundary.py`](proofs/algebraic/replay_mixed_boundary.py), [`proofs/algebraic/MIXED_BOUNDARY_CERTIFICATES.json`](proofs/algebraic/MIXED_BOUNDARY_CERTIFICATES.json)) |
| 13 | `T2-first-order-spectral-envelope` | Exact | First-order $1/R$ boundary expansion, sextic contact $r_0$, and coefficient $C_*$ ([`proofs/bifurcation/stage5_first_order_critic_replay.py`](proofs/bifurcation/stage5_first_order_critic_replay.py), [`proofs/algebraic/first_order_boundary_replay.py`](proofs/algebraic/first_order_boundary_replay.py)) |
| 14 | `T2-T1-asymptotic-completeness` | Exact + Arb | Exact decomposition, tangent derivatives, resultant, and finite-$R$ crossing control ([`proofs/algebraic/stage5_asymptotic_replay.py`](proofs/algebraic/stage5_asymptotic_replay.py)) |
| 15 | `T2-half-polytope-quadratic-GES` | Exact | Exact rational Sylvester minors of $Q$ and $-M_Q(w_k)$ at all 36 substrate-rich half-polytope vertices ([`search/critic_wave9_10/c6_gas_certs.py`](search/critic_wave9_10/c6_gas_certs.py)) |
| 16 | `T2-radial-and-no-common-quadratic` | Exact | Symbolic radial reduction identity (7D, 11D), dimension-independent no-common-$Q$ proof, and 8-cycle Markov Dirichlet identity ([`search/radial_lyapunov/verify_radial_and_no_common_Q_T2.py`](search/radial_lyapunov/verify_radial_and_no_common_Q_T2.py), [`search/midpoint_contraction/verify_analytic_gas_T2.py`](search/midpoint_contraction/verify_analytic_gas_T2.py)) |
| 17 | `T2-T1-T0-switching-radial-duals-pulses` | Exact + Arb + Num | Independent replay of `SW-1` switching instability, radial GAS controls, `FK-1`/`FK-2` Farkas duals, and Radau pulse controls ([`search/critic_wave10br_11d/replay.py`](search/critic_wave10br_11d/replay.py)) |
| 18 | `T2-T1-idx40-ten-facet-Bernstein` | Exact + Arb | Product-simplex Bernstein lower bounds across all 10 boundary facets of `SW-1` ([`search/critic_wave10br_11d/bernstein.py`](search/critic_wave10br_11d/bernstein.py)) |
| 19 | `T2-diagonal-entropy-Farkas` | Exact | Exact rational Farkas obstruction to weighted-species relative entropy $G_w$ at `FK-1` ([`search/critic_wave6/t2_gw_obstruction.py`](search/critic_wave6/t2_gw_obstruction.py)) |
| 20 | `T2-slow-compound-identities` | Exact | 3D slow ODE second additive compound $J_3^{[2]}$, Hodge conjugacy, and realizability ([`search/slow3d_gas_critic_and_probe/part1_critic_t2.py`](search/slow3d_gas_critic_and_probe/part1_critic_t2.py)) |
| 21 | `T2-slow-asymmetric-weight-identities` | Exact | Exact rational identities for asymmetric slow-limit dual-$L^1$ weights $W = (1,1,w,w)$ ([`search/slow3d_gas_critic_and_probe/probe1_exact_bounds.py`](search/slow3d_gas_critic_and_probe/probe1_exact_bounds.py)) |
| 22 | `T2-equal-Kd-entropy-identity` | Exact | Exact equal-$K_d$ entropic storage/dissipation identities ($k=1,2,3$) and unequal-$K_d$ curl defect ([`search/single_arc_dissipativity/t6_entropic_identity_T2.py`](search/single_arc_dissipativity/t6_entropic_identity_T2.py)) |
| 23 | `T2-T1-slow-benchmark-coverage` | Exact + Arb | 200 slow-limit benchmarks: `101/200` exact rational, `170/200` arm-decoupled interval, `15` coupled interval additions (`185/200` combined) ([`search/slow3d_gas_proof/cert_arm.py`](search/slow3d_gas_proof/cert_arm.py), [`search/slow3d_gas_critic_and_probe/certify_coupled_sK_t1.py`](search/slow3d_gas_critic_and_probe/certify_coupled_sK_t1.py)) |
| 24 | `values-export` | Exact | Byte-for-byte verification of all 424 exported LaTeX macros, including `\PoneReplayChecks` $=24$ (counted from `--list-checks`) ([`scripts/export_paper1_values.py`](scripts/export_paper1_values.py), [`paper1/generated/values.tex`](paper1/generated/values.tex)) |

Check 4 compares the mathematical summary fields of the criticality manifest (`physical_chart`, `eigenvector_convention`, `omega`, `k`, `slope`, `physical_l1`, `pairing_modulus`, `eigenvector_puncture_one_based`). It does not compare `spectral_manifest_sha256`, which hashes the bytes of the source-workspace `contiguous_cycle_3plus2` manifest. That manifest's `command` field was shortened for this archive, so recomputing the hash here gives a different value. The archived `summary` blocks are unchanged.

With `--full`, an additional exploratory check (`T0-single-arm-threshold-and-persistence`) runs [`search/critic_wave9_10/c8_slow222_threshold_and_persistence.py`](search/critic_wave9_10/c8_slow222_threshold_and_persistence.py).

## Witness Crosswalk (Manuscript Labels to Archive Paths)

| Manuscript ID | Description | Frozen Data & Replay Paths |
|---|---|---|
| `H1` | Reversible Hopf witness ($R = 14178191/5000000$, $b_i/c_i = 10^{-10}$) | [`search/finite_R_proof/data/revwit_R28356382_b1e-10.json`](search/finite_R_proof/data/revwit_R28356382_b1e-10.json) · [`search/numerical/certify_hopf.py`](search/numerical/certify_hopf.py) |
| `H2` | Reversible Hopf witness ($R = 70891/25000$, $b_i/c_i = 10^{-8}$) | [`search/finite_R_proof/data/revwit_R283564_b1e-8.json`](search/finite_R_proof/data/revwit_R283564_b1e-8.json) · [`search/numerical/certify_hopf.py`](search/numerical/certify_hopf.py) |
| `H3` | Reversible Hopf witness ($R = 70891/25000$, $b_i/c_i = 10^{-7}$) | [`search/finite_R_proof/data/revwit_R283564_b1e-7.json`](search/finite_R_proof/data/revwit_R283564_b1e-7.json) · [`search/numerical/certify_hopf.py`](search/numerical/certify_hopf.py) |
| `H4` | Reversible Hopf witness ($R = 709/250$, $b_i/c_i = 10^{-5}$) | [`search/finite_R_proof/data/revwit_R2836_b1e-5.json`](search/finite_R_proof/data/revwit_R2836_b1e-5.json) · [`search/numerical/certify_hopf.py`](search/numerical/certify_hopf.py) |
| `H5` | Reversible Hopf witness ($R = 71/25$, $b_i/c_i = 10^{-4}$) | [`search/finite_R_proof/data/revwit_R284_b1e-4.json`](search/finite_R_proof/data/revwit_R284_b1e-4.json) · [`search/numerical/certify_hopf.py`](search/numerical/certify_hopf.py) |
| `H6` | Reversible Hopf witness ($R = 71/25$, $b_i/c_i = 10^{-3}$) | [`search/finite_R_proof/data/revwit_R284_b1e-3.json`](search/finite_R_proof/data/revwit_R284_b1e-3.json) · [`search/numerical/certify_hopf.py`](search/numerical/certify_hopf.py) |
| `SW-1` | Switching-separation & radial quadratic GAS witness (`idx40`) | [`search/radial_lyapunov/data/idx40_radial_gas_T1.json`](search/radial_lyapunov/data/idx40_radial_gas_T1.json), [`search/radial_lyapunov/data/idx40_switching_T1.json`](search/radial_lyapunov/data/idx40_switching_T1.json), [`search/critic_wave10br_11d/replay_results.json`](search/critic_wave10br_11d/replay_results.json), [`search/critic_wave10br_11d/bernstein_deficit.json`](search/critic_wave10br_11d/bernstein_deficit.json) · [`search/critic_wave10br_11d/replay.py`](search/critic_wave10br_11d/replay.py), [`search/critic_wave10br_11d/bernstein.py`](search/critic_wave10br_11d/bernstein.py) |
| `FK-1` | Near-parity quadratic & weighted-species relative-entropy Farkas obstruction (`Wave6B`) | [`search/quadrant_gas_proof/data/gw_obstruction_T2.json`](search/quadrant_gas_proof/data/gw_obstruction_T2.json), [`search/radial_lyapunov/data/farkas_obstructions_T1_T2.json`](search/radial_lyapunov/data/farkas_obstructions_T1_T2.json), [`search/radial_lyapunov/data/radial_witnesses_T0.json`](search/radial_lyapunov/data/radial_witnesses_T0.json) · [`search/critic_wave6/t2_gw_obstruction.py`](search/critic_wave6/t2_gw_obstruction.py), [`search/critic_wave10br_11d/replay.py`](search/critic_wave10br_11d/replay.py) |
| `FK-2` | Ordered quadratic Farkas obstruction outside the half-polytope (`idx37`) | [`search/midpoint_contraction/data/survey_7d_11d.json`](search/midpoint_contraction/data/survey_7d_11d.json), [`search/midpoint_contraction/data/half_polytope_results.json`](search/midpoint_contraction/data/half_polytope_results.json), [`search/critic_wave9_10/data/c7b_switching_exact_classes.json`](search/critic_wave9_10/data/c7b_switching_exact_classes.json), [`search/radial_lyapunov/data/farkas_obstructions_T1_T2.json`](search/radial_lyapunov/data/farkas_obstructions_T1_T2.json), [`search/radial_lyapunov/data/radial_witnesses_T0.json`](search/radial_lyapunov/data/radial_witnesses_T0.json) · [`search/critic_wave10br_11d/replay.py`](search/critic_wave10br_11d/replay.py) |

## Control, Survey & Pulse Crosswalk (Manuscript Labels to Archive Paths)

| Manuscript ID | Description | Frozen Data & Replay Paths | Check |
|---|---|---|---|
| `RC-1` | Full ring factorization controls (10 ring patterns up to dim 11) | [`search/universal_ring/data/factorization_verification.json`](search/universal_ring/data/factorization_verification.json) · [`search/universal_ring/verify_factorization.py`](search/universal_ring/verify_factorization.py) | Check 1 |
| `RC-2` | Slow ring factorization controls (5 slow ring patterns) | [`search/universal_ring/data/k1_k2_and_slow_T2.json`](search/universal_ring/data/k1_k2_and_slow_T2.json) · [`search/universal_ring/prove_k1_k2_and_slow.py`](search/universal_ring/prove_k1_k2_and_slow.py) | Check 2 |
| `RC-3` | Full unordered $(2,2,2)$ 11D equilibrium with four complex RHP roots (numerical diagnostic) | [`search/universal_ring/data/extra_probes.json`](search/universal_ring/data/extra_probes.json) (`rhp_21_222.222_4cpx`) | Check 5 |
| `RC-4` | Slow single-arm limiting secant diagnostic $\cos^{2m-1}(\pi/(2m-1))$ (numerical diagnostic) | [`search/critic_wave9_10/c8_slow222_threshold_and_persistence.py`](search/critic_wave9_10/c8_slow222_threshold_and_persistence.py) & [`paper1/generated/archive_constants.json`](paper1/generated/archive_constants.json) (`slow_secant_m3_diagnostic`) | `--full` Check 25 |
| `RC-5` | Exploratory numerical search for ordered $(3,1)$ equilibrium instability (negative) | [`search/universal_ring/data/extra_probes.json`](search/universal_ring/data/extra_probes.json) (`k3_31_33`) | — (frozen record) |
| `RC-6` | Exploratory numerical search for ordered $A\text{-}B\text{-}A\text{-}B$ equilibrium instability (negative) | [`search/universal_ring/data/k3_abab_rhp_results.json`](search/universal_ring/data/k3_abab_rhp_results.json) (`abab`) | — (frozen record; its `offeq_ordered_c` off-equilibrium witness is reused by Check 3) |
| `RS-1` | Substrate-rich radial quadratic feasibility survey (58/60 instances, initial survey + follow-up) | [`search/radial_lyapunov/data/radial_survey_60_T0.json`](search/radial_lyapunov/data/radial_survey_60_T0.json) & [`search/radial_lyapunov/data/hard_cases_resolved_T0.json`](search/radial_lyapunov/data/hard_cases_resolved_T0.json) | Check 24 (`values-export` parses the 58/60 counts) |
| `EP-1` | Slow open-arc unequal-$K_d$ entropic pulse test (numerical check) | [`search/single_arc_dissipativity/data/t14_certify_entropic.json`](search/single_arc_dissipativity/data/t14_certify_entropic.json) & [`search/critic_wave10br_11d/replay_results.json`](search/critic_wave10br_11d/replay_results.json) (`arc_Radau_T0`) | Check 17 |
| `EP-2` | Full open-arc unequal-$K_d$ entropic pulse test (numerical check) | [`search/single_arc_dissipativity/data/t14_certify_entropic.json`](search/single_arc_dissipativity/data/t14_certify_entropic.json) & [`search/critic_wave10br_11d/replay_results.json`](search/critic_wave10br_11d/replay_results.json) (`arc_Radau_T0`) | Check 17 |

Rows marked "frozen record" are exploratory numerical searches archived as data; no default check replays the search itself.

## Standalone Figure Reproduction

[`paper1/make_figures.py`](paper1/make_figures.py) rebuilds Figures 1–4 from the frozen certificate data in this archive. Before drawing, it checks every record it plots (for example, the six reversible Hopf witnesses, the ordered $(3,2)$ Hopf crossing, and the repaired switching monodromy radius). Run it from the archive root:

```bash
# All four figures: Fig. 1 (TikZ via Tectonic) and Figs. 2-4 (Matplotlib)
python3 paper1/make_figures.py

# Figs. 2-4 only; Tectonic is not needed
python3 paper1/make_figures.py --matplotlib-only
```

| Figure | Output | Source | Toolchain |
|---|---|---|---|
| 1 | `paper1/fig1_ring_architectures.pdf` | [`paper1/fig1_ring_architectures.tex`](paper1/fig1_ring_architectures.tex) + [`paper1/lab-crn.tex`](paper1/lab-crn.tex) | Tectonic |
| 2 | `paper1/fig2_finite_R_stability_map.pdf` | [`paper1/make_figures.py`](paper1/make_figures.py) | Matplotlib |
| 3 | `paper1/fig3_quadratic_hierarchy.pdf` | [`paper1/make_figures.py`](paper1/make_figures.py) | Matplotlib |
| 4 | `paper1/fig4_switching_separation.pdf` | [`paper1/make_figures.py`](paper1/make_figures.py) | Matplotlib |

- Each PDF is drawn at the SIADS text width (156.2 mm) and is meant to be included at natural size. Fonts are embedded, and the metadata is deterministic. The shared style table is [`lab_utils/figure_style.py`](lab_utils/figure_style.py).
- If `tectonic` is not on `PATH`, the script prints a notice, skips Fig. 1, and still builds Figs. 2–4 (exit code 0). If `pdftoppm` is missing, only the Fig. 1 PNG preview is skipped. Figs. 2–4 previews are written by Matplotlib.
- Outputs go to `paper1/` and `paper1/qa_previews/`, which [`.gitignore`](.gitignore) ignores. `scripts/reproduce_paper1.sh` never writes into the archive.
- Fig. 1 also reads [`experiments/runs/p002-wave9a-universal-ring-20261205/manifest.json`](experiments/runs/p002-wave9a-universal-ring-20261205/manifest.json) and the $(3,2)$ crossing manifest. Fig. 2 reads [`search/finite_R_proof/data/revwit_eig_check.json`](search/finite_R_proof/data/revwit_eig_check.json), and Fig. 3 reads [`search/critic_wave6/t2_gw_obstruction.json`](search/critic_wave6/t2_gw_obstruction.json).
- With the tested environment in [`REPLAY_ENV.txt`](REPLAY_ENV.txt), the four PDFs this script produces are byte-identical to the figure PDFs used in the manuscript build.

## Frozen Provenance Inputs

[`scripts/export_paper1_values.py`](scripts/export_paper1_values.py) regenerates the 424 macros from the frozen data in `search/`, `proofs/algebraic/`, and `experiments/runs/`. A few display constants have no `search/*/data` JSON record. They are stored in one transparent file, [`paper1/generated/archive_constants.json`](paper1/generated/archive_constants.json), which the export script reads for the byte-identity check (`values-export`, Check 24). Each entry has a `provenance` note, and each value is cross-checked as listed below.

| Key | Macros | Cross-check |
|---|---|---|
| `companion_slow_factor` | `\PoneSlowFactor` ($8$) and `\PoneSlowSmallRatioThreshold` ($1/8$) | Taken from the companion study ([10.5281/zenodo.24894029](https://doi.org/10.5281/zenodo.24894029)) |
| `slow_secant_m3_diagnostic` | `\PoneSlowSecantMThreeDiagnostic` ($\cos^5(\pi/5)\approx 0.34657$) | The export script compares it with $\cos^5(\pi/5)$. `--full` Check 25 reruns the numerical threshold probe ([`search/critic_wave9_10/c8_slow222_threshold_and_persistence.py`](search/critic_wave9_10/c8_slow222_threshold_and_persistence.py)) |
| `three_step_passivity_difference` | `\PoneThreeStepPassivityDifference` (exact rational) | The export script compares it with `k3.off_eq_diff_sq` in [`search/universal_ring/data/k3_abab_rhp_results.json`](search/universal_ring/data/k3_abab_rhp_results.json) |
| `half_polytope_inputs` | `\PoneHalfAssociation`, `\PoneHalfDissociation`, `\PoneHalfCatalytic`, `\PoneHalfFreeEnzymes`, `\PoneHalfFlux` | Rates and flux of the substrate-rich half-polytope certificate in [`search/critic_wave9_10/data/c6_gas_certs.json`](search/critic_wave9_10/data/c6_gas_certs.json) (`halfpoly_subrich`) |
| `slow_explicit_t2_counts` | `\PoneSlowExplicitTTwoWeak` ($87$), `\PoneSlowExplicitTTwoGeneral` ($14$), `\PoneSlowExplicitTTwo` ($101$ of $200$) | Check 23 (`T2-T1-slow-benchmark-coverage`) recomputes the counts in exact rational arithmetic. The export script checks weak + general = total and that the benchmark count is 200 |

## Archive Hygiene

The archive contains no absolute workstation paths, user names, Zenodo deposit metadata, macOS Finder files, Python bytecode caches, or Git metadata. In the frozen manifests copied from the source workspace, only the `command` metadata was shortened to archive-relative form, and the `inputs` hashes of non-archived workspace notes were removed. Their `summary` blocks are unchanged.
