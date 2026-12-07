#!/usr/bin/env python3
"""Render Paper 1's figures from frozen certificates and live 7D solutions.

Every PDF is built at its final SIADS print width (156.2 mm text width) and is meant to be
included without rescaling. Figure 1 is standalone TikZ; Figures 2-4 are Matplotlib.

Standalone archive usage (run from the archive root):
    python3 paper1/make_figures.py                    # Figures 1-4 (Fig. 1 needs `tectonic`)
    python3 paper1/make_figures.py --matplotlib-only  # Figures 2-4 with Matplotlib only
Without `tectonic` on PATH, Fig. 1 compilation is skipped with a notice and Figs. 2-4 are
still built. PNG previews of Fig. 1 need `pdftoppm` and are skipped when it is absent.
"""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

PAPER = Path(__file__).resolve().parent
PROJECT = PAPER.parent
# Standalone archive: the bundled lab_utils package lives at the archive root.
sys.path.insert(0, str(PROJECT))
from lab_utils.figure_style import (
    MM_PER_INCH, PALETTE, apply_journal_style, save_journal_figure, width_in,
)

apply_journal_style("siam")
# The bundled Computer Modern files carry odd head timestamps that fontTools reports on embed.
logging.getLogger("fontTools").setLevel(logging.ERROR)
TTF = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
plt.rcParams.update({
    # Matplotlib ships Computer Modern under the family name cmr10.
    "font.serif": ["cmr10"],
    "axes.formatter.use_mathtext": True,
    "font.size": 8.5,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "text.color": PALETTE["ink"],
    "figure.constrained_layout.use": False,
    "path.simplify": False,
})
BOLD = FontProperties(fname=TTF / "cmb10.ttf", size=9.0)
STIX = FontProperties(family="STIXGeneral", size=13)
WIDTH_IN = width_in("siam")
WIDTH_MM = WIDTH_IN * MM_PER_INCH

BLUE = PALETTE["blue"]
GREEN = PALETTE["bluish_green"]
ORANGE = PALETTE["vermilion"]
INK = PALETTE["ink"]
MUTED = PALETTE["muted"]
BLUE_TINT = "#E1EFF7"
REGION_BLUE = "#C6DFEF"  # darker, so it stays apart from NEUTRAL in grayscale
GREEN_TINT = "#DDF1EA"
AMBER_TINT = "#F8EBCC"
NEUTRAL = "#F2F2F2"
GROUP = np.array([4, 4, 5, 5])
KEEP = np.array([0, 1, 2, 6, 7, 8, 9])
SPECIES = ("S1", "S2", "S3", "S4", "K", "F", "C1", "C2", "C3", "C4")
REPAIR = "search/critic_wave10br_11d/replay_results.json"
RADIAL = "search/radial_lyapunov/data"


def read(path):
    return json.loads((PROJECT / path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rational_array(values):
    return np.array([float(Fraction(value)) for value in values])


def save(fig, stem):
    fig.canvas.draw()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    slack = 1e-6  # inches, for canvas-filling axes
    require(bbox.x0 >= -slack and bbox.y0 >= -slack
            and bbox.x1 <= width + slack and bbox.y1 <= height + slack,
            f"Figure content outside the canvas: {stem} ({bbox.bounds})")
    save_journal_figure(fig, PAPER / stem, require_epoch=False)
    plt.close(fig)


def canvas(height_mm):
    return plt.figure(figsize=(WIDTH_IN, height_mm / MM_PER_INCH))


def axes_mm(fig, left, bottom, width, height, **kwargs):
    """Add an axes placed in millimetres from the lower-left corner of the canvas."""
    total_w, total_h = (size * MM_PER_INCH for size in fig.get_size_inches())
    return fig.add_axes((left / total_w, bottom / total_h, width / total_w, height / total_h),
                        **kwargs)


def tag_mm(fig, letter, x, y):
    total_w, total_h = (size * MM_PER_INCH for size in fig.get_size_inches())
    fig.text(x / total_w, y / total_h, f"({letter})", fontproperties=BOLD,
             ha="left", va="top")


def build_tikz(stem):
    """Compile a standalone TikZ figure deterministically, keeping only the PDF and preview."""
    env = dict(os.environ, SOURCE_DATE_EPOCH="0")
    # Optionally keep Tectonic's bundle beside pip's cache instead of the home directory.
    if "TECTONIC_CACHE_DIR" not in env and "PIP_CACHE_DIR" in env:
        env["TECTONIC_CACHE_DIR"] = str(Path(env["PIP_CACHE_DIR"]).parent / "tectonic")
    with tempfile.TemporaryDirectory() as out:
        run = subprocess.run(
            ["tectonic", "-X", "compile", f"{stem}.tex", "--outdir", out, "--keep-logs"],
            cwd=PAPER, env=env, capture_output=True, text=True,
        )
        require(run.returncode == 0, f"Tectonic failed for {stem}:\n{run.stderr}")
        log = (Path(out) / f"{stem}.log").read_text(encoding="utf-8", errors="replace")
        require("Missing character" not in log and "Overfull" not in log,
                f"Tectonic log reports missing glyphs or overfull boxes: {stem}")
        shutil.copyfile(Path(out) / f"{stem}.pdf", PAPER / f"{stem}.pdf")
    if shutil.which("pdftoppm") is None:
        print(f"pdftoppm not found on PATH: skipping the PNG preview of {stem}.pdf.")
        return False
    preview = PAPER / "qa_previews"
    preview.mkdir(exist_ok=True)
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile",
                    str(PAPER / f"{stem}.pdf"), str(preview / stem)], check=True)
    return True


def figure_architectures(compile_tikz=True):
    """Validate the frozen records behind Fig. 1, then compile its TikZ source if requested.

    Returns (pdf_built, png_built).
    """
    theorem = read("experiments/runs/p002-wave9a-universal-ring-20261205/manifest.json")["summary"]
    cases = read("search/critic_wave9_10/data/c3b_abab_and_32fix.json")
    crossing = read("experiments/runs/contiguous_cycle_3plus2/manifest.json")["summary"]
    require(theorem["universal_theorem"] and cases["fix_32"]["strict_order"]
            and cases["fix_32"]["b_pos"], "Missing ordered ring data")
    require(all(Fraction(value) > 0 for value in crossing["crossing_slope"])
            and set(crossing["quotient_routh_signs"]) == {1}, "Invalid ordered Hopf record")
    require(cases["own_offeq_witness"]["order_ok"]
            and cases["own_offeq_witness"]["rhp_count"] == 2, "Invalid interleaved witness")

    if not compile_tikz:
        print("Fig. 1 records validated; TikZ compilation skipped (--matplotlib-only).")
        return False, False
    if shutil.which("tectonic") is None:
        print("tectonic not found on PATH: skipping Fig. 1 (fig1_ring_architectures.tex) TikZ "
              "compilation. Figs. 2-4 are still built. Install Tectonic "
              "(https://tectonic-typesetting.github.io) to build all four figures.")
        return False, False
    return True, build_tikz("fig1_ring_architectures")


def figure_finite_ratio():
    proof = "search/finite_R_proof/data"
    all_b = read(f"{proof}/K_b_R1_2.835.json")
    zero_b = read(f"{proof}/K_b0_R1_2.8356.json")
    require(all_b["exact_replay"] == zero_b["exact_replay"] == "OK", "Invalid cutoff records")
    star, starstar = (Fraction(record["rhi"]) for record in (all_b, zero_b))
    detachment = read("search/finite_R_detachment/data/minpoly_Rdet.json")
    det = Fraction(detachment["R_det_decimal"])
    require(star < starstar < det and detachment["irreducible_over_Q"], "Invalid detachment")
    mixed = read("proofs/algebraic/MIXED_BOUNDARY_CERTIFICATES.json")["exact_gain_bounds"]
    mixed = mixed["uniform_mixed_exclusion"]
    hi, lo = (float(Fraction(mixed[key])) for key in ("rho_K_min", "rho_F_min"))
    envelope = read("experiments/runs/first_order_boundary/manifest.json")["summary"]
    r0, cstar = (float(sum(map(Fraction, envelope[key])) / 2)
                 for key in ("r0", "first_order_coefficient"))
    files = sorted((PROJECT / proof).glob("revwit_R*.json"))
    rows = [read(path.relative_to(PROJECT)) for path in files]
    eig = read(f"{proof}/revwit_eig_check.json")
    require(len(rows) == 6 and set(eig) == {path.name for path in files}
            and all(row["all_a_b_c_positive"] for row in rows)
            and all(row["all_b_positive"] and Fraction(row["max_other_real"]) < 0
                    for row in eig.values()), "Missing reversible witnesses or stable complements")
    for row in rows:
        ell_one_upper = Fraction(row["l1_interval"].strip("[]").split(",")[1].strip())
        slope_lower = Fraction(row["transversality_interval"].strip("[]").split(",")[0])
        require(ell_one_upper < 0 < slope_lower, "Unexpected Hopf or crossing sign")
    counts = Counter((Fraction(row["R"]), Fraction(row["r"])) for row in rows)
    require(len(counts) == 4 and all(R > det and R * r > 1 for R, r in counts),
            "Incorrect witness coordinates")

    fig = canvas(124)
    ax = axes_mm(fig, 16, 59, 82, 58)
    bottom, top = 0.31, 3.65
    ax.set(xscale="log", yscale="log", xlim=(bottom, top), ylim=(bottom, top),
           xlabel=r"$\rho_K$", ylabel=r"$\rho_F$")
    ticks = (1/3, 1/2, 1, 2, 3)
    labels = dict(zip(ticks, (r"$1/3$", r"$1/2$", "1", "2", "3"), strict=True))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FuncFormatter(lambda value, _: labels[value]))
        axis.set_minor_locator(NullLocator())

    ax.add_patch(Rectangle((1, 1), top - 1, top - 1, facecolor=NEUTRAL, lw=0, zorder=0))
    ax.add_patch(Rectangle((hi, lo), top - hi, 1 - lo, facecolor=AMBER_TINT,
                           edgecolor="#9C6E12", hatch="////", lw=0.55, zorder=2))
    ax.add_patch(Rectangle((lo, hi), 1 - lo, top - hi, facecolor=AMBER_TINT,
                           edgecolor="#9C6E12", hatch="////", lw=0.55, zorder=2))
    xx = np.geomspace(1 / float(star), float(star), 450)
    ext = np.geomspace(1 / float(starstar), float(starstar), 450)
    ax.fill_between(xx, 1 / xx, float(star), color=REGION_BLUE, zorder=1)
    ax.plot(xx, np.full_like(xx, float(star)), color=BLUE, lw=1.2, zorder=3)
    ax.plot([float(star)] * 2, [1 / float(star), float(star)], color=BLUE, lw=1.2, zorder=3)
    ax.plot(ext, np.full_like(ext, float(starstar)), color=INK, ls=(0, (2, 2)),
            lw=1.0, zorder=3)
    ax.plot([float(starstar)] * 2, [1 / float(starstar), float(starstar)],
            color=INK, ls=(0, (2, 2)), lw=1.0, zorder=3)
    ax.plot((1, 1, top), (top, 1, 1), color=MUTED, ls=":", lw=1.0, zorder=3)
    xx = np.geomspace(bottom, 1 / bottom, 450)
    ax.plot(xx, 1 / xx, color=MUTED, lw=1.05, zorder=3)
    for R, r in counts:
        ax.plot(float(R), float(r), marker="D", color=ORANGE, ms=3.6, zorder=5)
    tag_mm(fig, "a", 2, 123)
    ax.annotate("Contact detail (b)", xy=(float(det), 1 / float(det)),
                xytext=(0.74, 0.39), fontsize=8, ha="left",
                arrowprops={"arrowstyle": "->", "lw": 0.85, "color": MUTED})

    key = axes_mm(fig, 104, 59, 51, 58, frameon=False)
    key.set(xlim=(0, 1), ylim=(0, 1))
    key.axis("off")
    entries = [
        (0.89, NEUTRAL, None, "Ordered quadrant"),
        (0.70, REGION_BLUE, BLUE, r"$R\leq R_*$, all $b_i\geq 0$" "\n" r"$\rho_K\rho_F\geq 1$"),
        (0.51, None, INK, r"$R\leq R_{**}$, $b_i=0$" "\n" r"$\rho_K\rho_F\geq 1$"),
        (0.32, AMBER_TINT, "#9C6E12", "Mixed exclusions"),
        (0.155, None, ORANGE, "Reversible Hopf\nSix certified witnesses"),
    ]
    for y, fill, edge, label in entries:
        if fill:
            key.add_patch(Rectangle((0.025, y - 0.022), 0.13, 0.044, facecolor=fill,
                                    edgecolor=edge or MUTED, lw=0.8,
                                    hatch="////" if fill == AMBER_TINT else None))
        elif edge == ORANGE:
            key.plot(0.09, y, marker="D", color=edge, ms=4.4)
        else:
            key.plot((0.025, 0.155), (y, y), color=edge, ls=(0, (2, 2)), lw=1.2)
        key.text(0.22, y, label, ha="left", va="center", fontsize=8.5, linespacing=1.3)
    key.text(0.22, 0.005, r"$R=\max(\rho_K,\rho_F)$", ha="left", va="bottom", fontsize=8.5)

    zoom = axes_mm(fig, 16, 12, 56, 29)
    tag_mm(fig, "b", 2, 47.5)
    zoom.set(xlim=(-0.5, 2.65), ylim=(-0.26, 1.45), xticks=(0, 1, 2),
             yticks=[], xlabel=r"$10^6(R-R_{\det})$")
    zoom.spines["left"].set_visible(False)
    zoom.grid(False)
    zoom.axvline(0, color=MUTED, lw=1.1)
    zoom.text(0.08, 1.24, r"$R_{\det}$", color=MUTED, fontsize=9.2)
    delta = 10**6
    close = [(float((R - det) * delta), count) for (R, _), count in sorted(counts.items())
             if (R - det) * delta < 2.65]
    require(len(close) == 2 and sum(count for _, count in close) == 3, "Invalid contact detail")
    for (x, count), y, label_x in zip(close, (0.16, 0.71), (0.26, 1.74), strict=True):
        zoom.plot(x, y, "D", color=ORANGE, ms=3.7)
        zoom.text(label_x, y, f"{count} " + ("witness" if count == 1 else "witnesses"),
                  fontsize=8, va="center", ha="left" if count == 1 else "right")
    zoom.text(0.0, 1.025, "Restricted contact", transform=zoom.transAxes,
              ha="left", va="bottom", fontsize=8.5)

    asym = axes_mm(fig, 95, 12, 57, 29)
    tag_mm(fig, "c", 80, 47.5)
    ratio = np.geomspace(10, 1000, 220)
    asym.set(xscale="log", xlabel=r"$R=\rho_K$", ylabel=r"$\rho_F$", xlim=(10, 1000),
             ylim=(r0 - 0.003, r0 + 0.028), yticks=(0.285, 0.300, 0.310))
    asym.xaxis.set_major_locator(FixedLocator((10, 100, 1000)))
    asym.xaxis.set_minor_locator(NullLocator())
    asym.axhline(r0, color=MUTED, lw=1.05, ls=":")
    asym.plot(ratio, r0 + cstar / ratio, color=GREEN, ls="--", lw=1.45)
    asym.text(57, r0 + 0.018, r"$r_0+C_*/R$" "\n" "asymptotic",
              fontsize=8.5, color="#00664B", ha="left", va="center", linespacing=1.2)
    save(fig, "fig2_finite_R_stability_map")


def figure_hierarchy():
    half = read("search/critic_wave9_10/data/c6_gas_certs.json")["halfpoly_subrich"]
    switch = read("search/critic_wave9_10/data/c7b_switching_exact_classes.json")
    repaired = read(REPAIR)
    entropy = read("search/critic_wave6/t2_gw_obstruction.json")
    require(half["all_36_vertex_LMIs_negdef_exact"]
            and switch["idx37_true_Pstar_vertices"]["det_I_plus_M_negative_certified"],
            "Missing half-polytope evidence")
    require(repaired["Farkas_partial_checks"]["verified_replacement_boundary_cuts"]
            and entropy["farkas_sum_all_components_positive"] and entropy["mu_positive"],
            "Missing Farkas evidence")

    fig = canvas(88)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH_MM), ylim=(0, 88))  # data units are printed millimetres
    ax.axis("off")

    def box(left, right, bottom, label, fill, height=11, size=10):
        ax.add_patch(FancyBboxPatch(
            (left, bottom), right - left, height,
            boxstyle="round,pad=0,rounding_size=1.8",
            facecolor=fill, edgecolor="#8C8C8C", lw=0.8))
        ax.text((left + right) / 2, bottom + height / 2, label, ha="center", va="center",
                fontsize=size)

    def relation(x, y, symbol):
        # Computer Modern mathtext lacks the AMS proper-subset glyph.
        ax.text(x, y, symbol, ha="center", va="center", fontproperties=STIX)

    def note(x, y, label):
        ax.text(x, y, label, ha="center", va="top", fontsize=8.5, linespacing=1.3)

    def title(y, letter, label):
        ax.text(2, y, f"({letter})", fontproperties=BOLD, va="top")
        ax.text(8.5, y, label, fontproperties=BOLD, va="top")

    # (a) one chain on the closed class and on the half-polytope
    title(87, "a", "Closed and half-polytope tests")
    box(2, 38, 68, r"$\emptyset=\mathcal{C}_{\mathrm{full}}$", NEUTRAL)
    relation(44.5, 73.5, "\u228a")
    box(51, 87, 68, r"$\mathcal{C}_{\mathrm{half}}(\mathcal{P}_*)$", BLUE_TINT)
    relation(100.5, 73.5, "\u2286")
    box(114, 154, 68, r"$\mathcal{C}_{\mathrm{arb}\text{-}\mathrm{switch}}(\mathcal{P}_*)$", BLUE_TINT)
    note(20, 65.5, "Saturation\nobstruction")
    note(69, 65.5, "Exact vertex\ncertificate")
    note(100.5, 65.5, "Strictness\nopen")
    # The switching witness lies outside both half-domain classes, so it spans both.
    ax.plot((51, 51, 154, 154), (56, 54, 54, 56), color=MUTED, lw=0.8)
    note(102.5, 52, "Ordered Farkas witness lies outside both classes")

    ax.plot((2, 154), (44.5, 44.5), color="#C7C7C7", lw=0.8)

    # (b) full-interior chain
    title(42, "b", "Full-interior switching and nonlinear decay")
    box(2, 46, 23, r"$\emptyset=\mathcal{C}_{\mathrm{arb}\text{-}\mathrm{switch}}(\mathcal{P})$", NEUTRAL)
    relation(53.5, 28.5, "\u228a")
    box(61, 115, 23,
        r"$\mathcal{C}_{\mathrm{radial}}=\mathcal{C}_{\mathrm{quad}\text{-}\mathrm{GES}}$", GREEN_TINT)
    relation(122.5, 28.5, "\u228a")
    box(130, 154, 23, r"$\mathcal{C}_{\mathrm{ordered}}$", NEUTRAL)
    note(53.5, 20.5, "Switching growth with\nradial quadratic decay")
    note(122.5, 20.5, "Two quadratic Farkas\nobstructions")

    # Separate baseline, deliberately outside both chains.
    box(2, 154, 1.5,
        r"Weighted-species relative entropy $G_w$: Farkas obstruction",
        AMBER_TINT, height=9.5)
    save(fig, "fig3_quadratic_hierarchy")


class MassAction7D:
    """Conservation chart with coordinates S1, S2, S3, C1, C2, C3, C4."""

    def __init__(self, data):
        self.a, self.b, self.c = (rational_array(data[key]) for key in "abc")
        self.totals = tuple(map(Fraction, (data["Stot"], *data["Etot"])))
        self.offset = np.zeros(10)
        self.offset[3:6] = self.totals
        self.lift_matrix = np.eye(10)[:, KEEP]
        self.lift_matrix[3] = -1
        self.lift_matrix[4, 3:5] = -1
        self.lift_matrix[5, 5:7] = -1
        unit = np.eye(10)
        self.binding = unit[6:] - unit[:4] - unit[GROUP]
        self.turnover = unit[[1, 2, 3, 0]] + unit[GROUP] - unit[6:]

    def lift(self, x):
        return self.offset + self.lift_matrix @ x

    def rhs(self, time, x):
        state = self.lift(x)
        bind = self.a * state[:4] * state[GROUP] - self.b * state[6:]
        cat = self.c * state[6:]
        return (bind @ self.binding + cat @ self.turnover)[KEEP]

    def jacobian(self, state):
        unit = np.eye(10)
        bind = ((self.a * state[GROUP])[:, None] * unit[:4]
                + (self.a * state[:4])[:, None] * unit[GROUP] - self.b[:, None] * unit[6:])
        cat = self.c[:, None] * unit[6:]
        return (self.binding.T @ bind + self.turnover.T @ cat)[KEEP] @ self.lift_matrix


def figure_switching():
    source = read(f"{RADIAL}/idx40_radial_gas_T1.json")
    switched = read(f"{RADIAL}/idx40_switching_T1.json")
    replay = read(REPAIR)
    certificate = read("search/critic_wave10br_11d/bernstein_deficit.json")
    require(tuple(replay["species_order"]) == SPECIES, "Unexpected species order")
    rows = [row for row in replay["switching_original_and_exact_repair"]
            if row["exact_points_in_common_class"]]
    require(len(rows) == 1, "Expected a unique repaired switching record")
    repair = rows[0]
    model = MassAction7D(source)
    for key in "abc":
        require(tuple(map(Fraction, switched[key])) == tuple(map(Fraction, source[key])),
                f"Mismatched switching parameters: {key}")
    points = repair["points_full_species_order"]
    require(len(points) == 2, "Expected a pair of switching states")
    for exact in points:
        s = tuple(map(Fraction, exact))
        totals = sum(s[:4]+s[6:]), s[4]+sum(s[6:8]), s[5]+sum(s[8:])
        require(totals == model.totals and min(s) > 0, "Switching point outside the class")
    jacobians = [model.jacobian(rational_array(state)) for state in points]
    require(all(np.max(np.linalg.eigvals(J).real) < 0 for J in jacobians),
            "A frozen matrix is not strictly Hurwitz")
    tau = rational_array([switched["tau1"], switched["tau2"]])
    flow1, flow2 = (expm(duration * J) for J, duration in zip(jacobians, tau, strict=True))
    monodromy = flow2 @ flow1
    rho = np.max(np.abs(np.linalg.eigvals(monodromy)))
    lo, hi = sorted(abs(float(Fraction(x))) for x in repair["repaired_real_root_rounded_outward"])
    require(lo - 2e-12 <= rho <= hi + 2e-12 and rho > 1, "Monodromy replay disagrees")
    cycles = np.arange(61)
    duration = sum(tau)
    norms = [np.linalg.norm(np.linalg.matrix_power(monodromy, k), ord=2) for k in cycles]
    frozen = [[np.linalg.norm(expm(k * duration * J), ord=2) for k in cycles]
              for J in jacobians]

    equilibrium = replay["radial_GAS_partial_checks"]["equilibrium_full_species_order_Arb"]
    full_eq = np.array([float(value.strip("[]").split(" +/- ")[0]) for value in equilibrium])
    eq = full_eq[KEEP]
    Q = np.array([rational_array(row) for row in source["Q_matrix"]])
    require(np.max(np.abs(model.lift(eq) - full_eq)) < 5e-14
            and np.max(np.abs(model.rhs(0, eq))) < 5e-14, "Equilibrium replay disagrees")
    require(np.array_equal(Q, Q.T) and np.min(np.linalg.eigvalsh(Q)) > 0,
            "Q is not positive definite")
    facets = certificate["facets"]
    require(set(facets) == set(SPECIES), "Incomplete boundary coverage")
    lower = min(Fraction(facet["minimum_lower_bound"], certificate["scale"])
                for facet in facets.values())
    require(lower > 0, "Nonpositive boundary certificate")
    stot, ktot, ftot = map(float, model.totals)
    # Corners with all substrate free on a single species, plus saturated enzyme pools.
    starts = np.zeros((5, 7))
    starts[:3, :3] = np.eye(3) * stot
    starts[4, 3], starts[4, 5] = ktot, ftot
    t = np.linspace(0, 140, 701)
    traces = []
    for start in starts:
        run = solve_ivp(model.rhs, (t[0], t[-1]), start, method="DOP853",
                        t_eval=t, rtol=3e-12, atol=3e-14)
        require(run.success, run.message)
        physical = model.offset[:, None] + model.lift_matrix @ run.y
        require(np.min(physical) >= -2e-12, "A trajectory left the compatibility class")
        diff = run.y - eq[:, None]
        values = np.einsum("it,ij,jt->t", diff, Q, diff)
        velocities = np.array([model.rhs(time, x) for time, x in zip(t, run.y.T, strict=True)]).T
        derivatives = 2 * np.einsum("it,ij,jt->t", diff, Q, velocities)
        require(np.all(values > 0) and np.all(np.diff(values) < 0) and np.all(derivatives < 0),
                "Sampled V or its derivative violates strict decay")
        traces.append(values)

    fig = canvas(78)
    ax = axes_mm(fig, 17, 12, 55, 58)
    bx = axes_mm(fig, 95, 12, 58, 58)
    tag_mm(fig, "a", 2, 77)
    tag_mm(fig, "b", 80, 77)
    ax.semilogy(cycles, norms, color=ORANGE, marker="D", markevery=10, ms=3.6, lw=1.5,
                label="Switched")
    ax.semilogy(cycles, frozen[0], color=BLUE, ls="--", label=r"Frozen $J_1$")
    ax.semilogy(cycles, frozen[1], color=GREEN, ls="-.", label=r"Frozen $J_2$")
    ax.axhline(1, color=MUTED, ls=":", lw=1)
    ax.set(xlim=(-1, 62), ylim=(1e-6, 1e4), xticks=(0, 20, 40, 60),
           xlabel=r"Periods $k$", ylabel=r"Operator norm $\Vert\cdot\Vert_2$")
    ax.yaxis.set_major_locator(FixedLocator((1e-6, 1e-4, 1e-2, 1, 1e2, 1e4)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.legend(loc="lower right", handlelength=2.4, borderaxespad=0.3, labelspacing=0.35)

    # S3, S4 and the both-pools start nearly coincide at late times. Staggered markers keep
    # each of them identifiable without moving any data.
    styles = (
        (r"$S_1$", {"color": BLUE, "ls": "-"}),
        (r"$S_2$", {"color": ORANGE, "ls": "--"}),
        (r"$S_3$", {"color": GREEN, "ls": "-", "lw": 1.1, "marker": "^", "ms": 4.6,
                    "markevery": (60, 150)}),
        (r"$S_4$", {"color": INK, "ls": ":", "lw": 2.2, "marker": "s", "ms": 4.0,
                             "markevery": (110, 150), "zorder": 5}),
        ("Both pools", {"color": PALETTE["purple"], "ls": (0, (5, 1.5, 1, 1.5)), "marker": "o",
                        "mfc": "white", "ms": 4.4, "markevery": (160, 150), "zorder": 4}),
    )
    for values, (label, style) in zip(traces, styles, strict=True):
        bx.semilogy(t, values, label=label, **style)
    bx.set(xlim=(0, 142), ylim=(1e-18, 1e3), xlabel=r"Time $t$",
           ylabel=r"Quadratic value $V(x(t))$", xticks=(0, 40, 80, 120))
    bx.yaxis.set_major_locator(FixedLocator((1e-16, 1e-12, 1e-8, 1e-4, 1)))
    bx.yaxis.set_minor_locator(NullLocator())
    bx.legend(loc="upper right", title="Initial state", title_fontsize=8, handlelength=2.8,
              borderaxespad=0.1, labelspacing=0.35)
    save(fig, "fig4_switching_separation")
    print(f"Repaired switching radius {rho:.12f}. Five monotone 7D solutions; facet bound {float(lower):.2e}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matplotlib-only", action="store_true",
                        help="build Figs. 2-4 with Matplotlib only (no tectonic needed)")
    args = parser.parse_args(argv)
    fig1_pdf, fig1_png = figure_architectures(compile_tikz=not args.matplotlib_only)
    figure_finite_ratio()
    figure_hierarchy()
    figure_switching()
    pdfs, pngs = 3 + fig1_pdf, 3 + fig1_png
    print(f"Wrote {pdfs} vector PDFs at {WIDTH_MM:.1f} mm class width and "
          f"{pngs} 300-DPI PNG previews in {PAPER}.")


if __name__ == "__main__":
    main()
