"""Publication-grade Matplotlib style table for Q1 journals (SIAM, Springer, Nature, PNAS, Science).

Design invariants (docs/publishing-standards.md §1.4 & scripts/audit_figures.py):
- Every figure is built at EXACT 1:1 final print size for its target venue (never rescaled in LaTeX,
  never distorted by ``bbox_inches="tight"``).
- Schematics (reaction networks, reduction diagrams, node-arrow graphs) belong in standalone TikZ
  (``shared/paper/tikz/lab-crn.tex``), NOT Matplotlib ``FancyArrowPatch``.
- Embedded TrueType fonts (``pdf.fonttype = 42``), deterministic metadata (``SOURCE_DATE_EPOCH``),
  and Okabe-Ito colorblind/grayscale-safe palette.
"""

from __future__ import annotations

import os
from pathlib import Path
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt

MM_PER_INCH = 25.4

# Venue artwork specifications (verify latest venue limits in paper/VENUE.md before drafting).
# SIAM textwidth (156.2 mm = 6.151 in) measured directly from siamonline250211.cls.
# Nature specs verified from Nature Portfolio Figure Guide (5-7 pt text, 8 pt bold lowercase panels).
# Springer / PNAS / Science dimensions marked to re-verify in paper/VENUE.md at Stage 2.
VENUES: dict[str, dict] = {
    "siam": {
        "text_mm": 156.2,       # 6.151 in (measured from siamonline250211.cls)
        "col_mm": 156.2,        # single-column journal
        "max_height_mm": 215.0,
        "font_pt": (6.0, 10.0),
        "line_pt_min": 0.75,    # SIAM recommends >= 1.0 pt for main curves (lines.linewidth=1.25)
        "family": "serif",
        "mathtext": "cm",       # matches Computer Modern body text in siamonline/siamart
        "panel_style": "paren_lower",  # (a), (b)
        "panel_pt": 9.0,
    },
    "springer": {
        "text_mm": 174.0,       # Springer full-page max (verify in VENUE.md)
        "col_mm": 84.0,         # Springer single column (129 mm = 1.5-col mid)
        "mid_mm": 129.0,
        "max_height_mm": 230.0,
        "font_pt": (7.0, 12.0),
        "line_pt_min": 0.3,     # Springer minimum 0.3 pt
        "family": "sans-serif",
        "mathtext": "dejavusans",
        "panel_style": "lower", # a, b
        "panel_pt": 9.0,
    },
    "nature": {
        "text_mm": 183.0,       # Nature double column (verified)
        "col_mm": 89.0,         # Nature single column (verified)
        "mid_mm": 120.0,
        "max_height_mm": 247.0,
        "font_pt": (5.0, 7.0),  # Nature ordinary text 5-7 pt
        "line_pt_min": 0.25,
        "family": "sans-serif",
        "mathtext": "dejavusans",
        "panel_style": "bold_lower",  # bold a, b at 8 pt
        "panel_pt": 8.0,
    },
    "pnas": {
        "text_mm": 178.0,       # PNAS double column (verified)
        "col_mm": 87.0,         # PNAS single column
        "mid_mm": 114.0,        # PNAS 1.5-column
        "max_height_mm": 230.0,
        "font_pt": (6.0, 12.0),
        "line_pt_min": 0.5,
        "family": "sans-serif",
        "mathtext": "dejavusans",
        "panel_style": "bold_upper",  # bold A, B
        "panel_pt": 9.0,
    },
    "science": {
        "text_mm": 184.0,       # Science 3-column full width (verified: 55-57 / 120-121 / 183-184 mm)
        "col_mm": 57.0,
        "mid_mm": 121.0,
        "max_height_mm": 230.0,
        "font_pt": (6.0, 8.0),
        "line_pt_min": 0.5,
        "family": "sans-serif",
        "mathtext": "dejavusans",
        "panel_style": "bold_upper",  # bold A, B
        "panel_pt": 9.0,
    },
}

# Legacy aliases retained ONLY so archived P001/P002 scripts do not crash if run locally.
# New manuscripts MUST use width_in(venue, span=...) instead (enforced by scripts/audit_figures.py).
SINGLE_COL_IN = 84.0 / MM_PER_INCH
MID_COL_IN = 129.0 / MM_PER_INCH      # Springer 1.5-column (NOT SIAM textwidth; SIAM is 156.2 mm)
FULL_COL_IN = 165.0 / MM_PER_INCH
NATURE_SINGLE_COL_IN = 89.0 / MM_PER_INCH
NATURE_DOUBLE_COL_IN = 183.0 / MM_PER_INCH
MAX_HEIGHT_IN = 230.0 / MM_PER_INCH

# Okabe-Ito colorblind-safe palette (chosen for strong luminance separation in grayscale too)
PALETTE = {
    "blue": "#0072B2",       # Stable / primary curve
    "vermilion": "#D55E00",  # Unstable / highlight / phase jump
    "bluish_green": "#009E73",
    "amber": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "ink": "#1A1A1A",        # Primary text / axes
    "muted": "#666666",      # Reference lines
}

_PRESET_ALIASES = {"math": "siam", "bio": "springer"}


def width_in(venue: str, span: str | float = "text") -> float:
    """Return exact physical figure width in inches for ``venue`` at 1:1 print scale.

    ``span`` may be ``"text"`` (full textwidth), ``"col"`` (single column), ``"mid"`` (1.5-col),
    or a float fraction in ``(0, 1]`` of ``text_mm`` (e.g., ``0.58`` for a ``0.58\\textwidth`` minipage).
    """
    key = _PRESET_ALIASES.get(venue.lower(), venue.lower())
    if key not in VENUES:
        raise ValueError(f"Unknown venue {venue!r}; expected one of {sorted(VENUES)}.")
    spec = VENUES[key]
    if isinstance(span, (int, float)):
        if not (0 < float(span) <= 1.0):
            raise ValueError(f"Numeric span must be in (0, 1], got {span!r}.")
        return (spec["text_mm"] * float(span)) / MM_PER_INCH
    if span == "text":
        return spec["text_mm"] / MM_PER_INCH
    if span == "col":
        return spec["col_mm"] / MM_PER_INCH
    if span == "mid":
        return spec.get("mid_mm", spec["text_mm"]) / MM_PER_INCH
    raise ValueError(f"Unknown span {span!r}; expected 'text', 'col', 'mid', or a float fraction.")


def apply_journal_style(venue: str | None = None, *, preset: str | None = None) -> None:
    """Configure Matplotlib rcParams for exact 1:1 publication vector PDF output.

    Pass the target venue explicitly (``"siam"``, ``"springer"``, ``"nature"``, ``"pnas"``,
    ``"science"``). Calling with no arguments raises ``ValueError`` (use ``preset=...`` only
    for legacy P001/P002 scripts).
    """
    raw = venue or preset
    if not raw:
        raise ValueError(
            "apply_journal_style(venue) requires an explicit venue "
            f"({', '.join(sorted(VENUES))}); no-argument default was removed to prevent font/width drift."
        )
    key = _PRESET_ALIASES.get(raw.lower(), raw.lower())
    if key not in VENUES:
        raise ValueError(f"Unknown venue {raw!r}; expected one of {sorted(VENUES)}.")
    spec = VENUES[key]

    base = {
        # Embedded TrueType fonts (mandatory for SIAM / Springer / Nature / arXiv)
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        # Final-size stroke weights (>= 0.5 pt floor across venues; data curves >= 1.25 pt)
        "lines.linewidth": 1.25,
        "lines.markersize": 5.0,
        "axes.linewidth": 0.8,
        "axes.edgecolor": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"],
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": False,
        "legend.frameon": False,
        # Exact 1:1 physical figsize preservation — NEVER tight-crop
        "figure.constrained_layout.use": True,
        "savefig.bbox": None,
        "savefig.format": "pdf",
        "figure.dpi": 300,
    }

    if spec["family"] == "serif":
        base.update({
            "font.family": "serif",
            # Put Matplotlib's bundled cmr10 first so Computer Modern works out-of-the-box on macOS/Linux
            # without silently falling back to STIXGeneral when "Computer Modern Roman" isn't installed.
            "font.serif": ["cmr10", "Computer Modern Roman", "CMU Serif", "STIXGeneral", "DejaVu Serif"],
            "axes.formatter.use_mathtext": True,
            "mathtext.fontset": spec["mathtext"],
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
        })
    elif key == "nature":
        base.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": spec["mathtext"],
            "font.size": 6.5,
            "axes.labelsize": 7.0,
            "axes.titlesize": 7.0,
            "xtick.labelsize": 6.0,
            "ytick.labelsize": 6.0,
            "legend.fontsize": 6.0,
            "lines.linewidth": 1.0,
            "lines.markersize": 4.0,
            "axes.linewidth": 0.65,
        })
    else:
        base.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": spec["mathtext"],
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
        })

    mpl.rcParams.update(base)


def panel_label(ax: plt.Axes, index: int, venue: str, *, x: float = -0.14, y: float = 1.04) -> None:
    """Place a venue-formatted panel identifier (``(a)``, **a**, or **A**) at axes fraction ``(x, y)``."""
    key = _PRESET_ALIASES.get(venue.lower(), venue.lower())
    spec = VENUES[key]
    letter = chr(ord("a") + index)
    style = spec["panel_style"]
    if style == "paren_lower":
        text, weight = f"({letter})", "bold"
    elif style == "bold_lower":
        text, weight = letter, "bold"
    elif style == "bold_upper":
        text, weight = letter.upper(), "bold"
    else:
        text, weight = letter, "bold"
    ax.text(
        x, y, text, transform=ax.transAxes,
        fontsize=spec["panel_pt"], fontweight=weight,
        color=PALETTE["ink"], ha="left", va="bottom",
    )


def save_journal_figure(fig: plt.Figure, path_without_ext: str | Path, *, require_epoch: bool = True) -> Path:
    """Save deterministic 1:1 vector PDF (no ``bbox_inches="tight"``) and 300-DPI PNG under ``qa_previews/``."""
    if require_epoch and "SOURCE_DATE_EPOCH" not in os.environ:
        raise RuntimeError(
            "SOURCE_DATE_EPOCH is unset. Run figure generation with SOURCE_DATE_EPOCH=0 "
            "for byte-deterministic PDF builds (or pass require_epoch=False in exploratory scripts)."
        )
    out = Path(path_without_ext)
    pdf_path = out.with_suffix(".pdf")
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches=None,
        metadata={"CreationDate": None, "Creator": None},
    )
    qa_dir = pdf_path.parent / "qa_previews"
    qa_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(qa_dir / f"{out.name}.png", format="png", dpi=300, bbox_inches=None)
    return pdf_path
