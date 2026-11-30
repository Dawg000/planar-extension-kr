"""Threshold amplitude of the initial noise against a swept parameter, from sweep_kr.py
sweeps that vary amp together with one or more other parameters.

  python amp_threshold.py SWEEP_DIR [SWEEP_DIR ...] [--x NAME] [--axis NAME]
      [--out amp_threshold.png] [--grow 2] [--decay 0.5] [--fit-range LO HI]
      [--ref-slope -2]

Examples:
  python amp_threshold.py z50_amp_threshold_s0 z50_amp_threshold_s1          # eps_dot sweep, vs Wi
  python amp_threshold.py z_tauR_amp_ed10_s0 --axis Z                        # tau_R sweep, vs Z
  python amp_threshold.py z_tauR_amp_ed10_s0 z_tauR_amp_ed4.64_s0 --axis Wi_R # collapse test

Which parameter is the threshold a function of:
  --x NAME     the swept parameter the brackets are taken along. Default: in each folder,
               the one parameter besides amp that the sweep varies (give --x if there are
               several). Any further swept parameters split the folder into series, one per
               combination of their values, except in threshold_search.py --zip folders,
               where the paired parameters form one series (default --x: the first).
  --axis NAME  what goes on the horizontal axis: a Params field (eps_dot, tau_R, D, ...) or
               Wi = eps_dot*lam, Wi_R = eps_dot*tau_R, Z = lam/(3 tau_R) (Rolie-Poly).
               Default: Wi when --x is eps_dot, otherwise --x itself. Folders that sweep
               different parameters can share a plot through a common --axis.

A case counts as grown if rms_final / rms_initial > --grow, decayed if < --decay, and
undecided otherwise (still in its transient when the run ended; left out of the brackets,
drawn grey). Cases that ended in an error, had no steady state, blew up or exceeded L_max
are skipped and listed.

For each series and value of --x the threshold is bracketed by the largest amp that decayed
and the smallest amp that grew above it; amp_c is their geometric mean. If every amp grew
the threshold lies below the smallest amp (downward triangle); if none grew, above the
largest (upward triangle). If some amp above the smallest grown one still decayed, the
point is flagged non-monotone (x) and left out of the fits.

Panels: (a) grown/decayed map, (b) amp_c against --axis, (c) amp_c * G / N1_base (amp is an
absolute peak added to C, so (c) is the threshold relative to the base stress).
--amp-measure rms_initial brackets the measured initial rms of the C fluctuation instead
of amp: the same thing up to a constant within one sweep, but comparable between sweeps
with and without log_conformation (where amp perturbs log C). Power-law
fits use the bracketed, monotone points (optionally only --axis values in --fit-range): the
drawn line is pooled over all series (the collapse test); each series' own exponent is in
the legend and printed. The dotted line has slope --ref-slope through the pooled points.
Writes the brackets to a .csv next to --out.
"""

import argparse
import csv
import dataclasses
import itertools
import json
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

from kr_solver import Params
from viz_common import INK, INK2, MUTED, SERIES, SURFACE
from viz_sweep import DECAY, GROW, style_plot

ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
ap.add_argument("dirs", nargs="+")
ap.add_argument("--x", help="swept parameter to bracket along (default: auto)")
ap.add_argument("--axis", help="horizontal axis: Params field, Wi, Wi_R or Z")
ap.add_argument("--out", default="amp_threshold.png")
ap.add_argument("--grow", type=float, default=2.0)
ap.add_argument("--decay", type=float, default=0.5)
ap.add_argument("--fit-range", type=float, nargs=2, metavar=("LO", "HI"))
ap.add_argument("--ref-slope", type=float, default=-2.0)
ap.add_argument(
    "--amp-measure",
    choices=("amp", "rms_initial"),
    default="amp",
    help="initial perturbation size to bracket: amp (the peak noise amplitude as set) or "
    "rms_initial (measured rms of the C fluctuation at t = 0; use it to compare sweeps "
    "with and without log_conformation, where amp perturbs log C instead of C)",
)
args = ap.parse_args()

DEFAULTS = {f.name: f.default for f in dataclasses.fields(Params)}
# numerical failures say nothing about the threshold (e.g. a large amp making C lose
# positive definiteness), so they are skipped like errors
SKIP = ("error", "no_steady_state", "blew_up", "exceeded_L_max")
skipped = []
DERIVED = {
    "Wi": (lambda p: p["eps_dot"] * p["lam"], "Wi = ε̇ λ"),
    "Wi_R": (lambda p: p["eps_dot"] * p["tau_R"], "Wi_R = ε̇ τ_R"),
    "Z": (lambda p: p["lam"] / (3 * p["tau_R"]), "Z = λ / (3 τ_R)"),
}


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def axis_value(name, p):
    if name in DERIVED:
        return DERIVED[name][0](p)
    if name not in p:
        raise SystemExit(f"--axis {name}: not a Params field or one of {sorted(DERIVED)}")
    return float(p[name])


def load(d):
    """Cases of one sweep folder: (x name, other swept names, list of case dicts)."""
    cfg = json.load(open(os.path.join(d, "config.json")))
    swept = [k for k in cfg["sweeps"] if k != "amp"]
    if "amp" not in cfg["sweeps"] or not swept:
        raise SystemExit(f"{d}: the sweep must vary amp and at least one other parameter")
    x = args.x
    if x is None:
        if len(swept) > 1 and not cfg.get("search", {}).get("zip", False):
            raise SystemExit(f"{d} sweeps {swept}: choose one with --x")
        x = swept[0]
    if x not in swept:
        raise SystemExit(f"{d}: --x {x} is not swept here (swept: {swept})")
    # a threshold_search.py --zip folder: the swept lists were paired, so they are one
    # path through parameter space, not a grid to split into series
    zipped = cfg.get("search", {}).get("zip", False)
    others = [] if zipped else [k for k in swept if k != x]
    cases = []
    for r in csv.DictReader(open(os.path.join(d, "results.csv"))):
        if r["status"].startswith(SKIP):
            skipped.append(f"{d} case {r['case']}: {r['status']}")
            continue
        p = {**DEFAULTS, **cfg["fixed"], **{k: num(v) for k, v in r.items()}}
        ratio = float(r["rms_final"]) / float(r["rms_initial"])
        p["_amp"] = float(p[args.amp_measure])
        p["outcome"] = (
            "grew" if ratio > args.grow else "decayed" if ratio < args.decay else "undecided"
        )
        cases.append(p)
    return x, others, cases


def bracket(rows):
    """(kind, amp_lo, amp_hi): kind is 'bracket', 'below' (every decided amp grew),
    'above' (none grew), 'nonmonotone' or None (nothing decided)."""
    grew = sorted(r["_amp"] for r in rows if r["outcome"] == "grew")
    dec = sorted(r["_amp"] for r in rows if r["outcome"] == "decayed")
    if not grew and not dec:
        return None, math.nan, math.nan
    if not grew:
        return "above", dec[-1], math.nan
    hi = grew[0]
    lo = [a for a in dec if a < hi]
    if any(a > hi for a in dec):
        return "nonmonotone", lo[-1] if lo else math.nan, hi
    if not lo:
        return "below", math.nan, hi
    return "bracket", lo[-1], hi


# --- brackets, per series (folder x values of the other swept parameters) -----------
loaded = [(d, *load(d)) for d in args.dirs]
xs = {x for _, x, _, _ in loaded}
axis = args.axis or ("Wi" if xs == {"eps_dot"} else xs.pop() if len(xs) == 1 else None)
if axis is None:
    raise SystemExit(f"folders sweep different parameters {sorted(xs)}: give a common --axis")
axis_label = DERIVED[axis][1] if axis in DERIVED else axis
MEASURE_LABEL = {
    "amp": "initial noise amplitude amp (peak, as set)",
    "rms_initial": "initial rms of the C fluctuation",
}[args.amp_measure]
SYM = "amp" if args.amp_measure == "amp" else "rms₀"

series = {}  # label -> list of case dicts
for d, x, others, cases in loaded:
    groups = defaultdict(list)
    for c in cases:
        groups[tuple(c[k] for k in others)].append(c)
    for key, cs in sorted(groups.items()):
        label = os.path.basename(os.path.normpath(d))
        if others:
            label += " (" + ", ".join(f"{k}={v:g}" for k, v in zip(others, key)) + ")"
        series[label] = (x, cs)
if len(series) > len(SERIES):
    raise SystemExit(f"{len(series)} series; at most {len(SERIES)}")

table = []
for label, (x, cs) in series.items():
    by_x = defaultdict(list)
    for c in cs:
        by_x[c[x]].append(c)
    for xv in sorted(by_x):
        rows = by_x[xv]
        kind, lo, hi = bracket(rows)
        table.append(
            dict(
                series=label,
                x_name=x,
                x=xv,
                axis=axis_value(axis, rows[0]),
                N1_base=rows[0]["N1_base"],
                G=float(rows[0]["G"]),
                measure=args.amp_measure,
                kind=kind,
                amp_lo=lo,
                amp_hi=hi,
                amp_c=math.sqrt(lo * hi) if kind == "bracket" else math.nan,
                n_undecided=sum(r["outcome"] == "undecided" for r in rows),
            )
        )

csv_path = os.path.splitext(args.out)[0] + ".csv"
with open(csv_path, "w", newline="") as f:
    w = csv.DictWriter(f, list(table[0]))
    w.writeheader()
    w.writerows(table)


def fit(rows, scale):
    """Power-law exponent of scale(row) * amp_c against the axis: (b, se, centroid, n)."""
    if args.fit_range:
        rows = [r for r in rows if args.fit_range[0] <= r["axis"] <= args.fit_range[1]]
    rows = [r for r in rows if r["kind"] == "bracket"]
    ax_vals = [r["axis"] for r in rows]
    if len(rows) < 2 or max(ax_vals) / min(ax_vals) < 1.05:  # no spread to fit along
        return math.nan, math.nan, None, len(rows)
    x = np.log([r["axis"] for r in rows])
    y = np.log([scale(r) * r["amp_c"] for r in rows])
    if len(rows) >= 4:
        (b, _), cov = np.polyfit(x, y, 1, cov=True)
        se = math.sqrt(cov[0, 0])
    else:
        b, se = np.polyfit(x, y, 1)[0], math.nan
    return float(b), se, (x.mean(), y.mean()), len(rows)


def exponent_text(b, se, n):
    if not np.isfinite(b):
        return f"no fit ({n} bracket{'' if n == 1 else 's'})"
    return f"exponent {b:.2f}" + (f" ± {se:.2f}" if np.isfinite(se) else "") + f" ({n})"


# --- figure ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
fig.patch.set_facecolor(SURFACE)
plain = FuncFormatter(lambda v, _: f"{v:g}")
for a in axes:
    style_plot(a)
    a.set_xscale("log")
    a.set_yscale("log")
    for ax in (a.xaxis, a.yaxis):
        ax.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.set_minor_locator(NullLocator())
        ax.set_major_formatter(plain)
    a.set_xlabel(axis_label, color=INK2, fontsize=9)

# (a) outcome map; series offset slightly along the axis so overlapping grids stay visible
ax = axes[0]
ns = len(series)
STYLE = {
    "grew": dict(color=GROW, mfc=GROW),
    "decayed": dict(color=DECAY, mfc=DECAY),
    "undecided": dict(color=MUTED, mfc="none"),
}
for k, (label, (x, cs)) in enumerate(series.items()):
    shift = 1.04 ** (k - (ns - 1) / 2)
    for c in cs:
        ax.plot(axis_value(axis, c) * shift, c["_amp"], "o", ms=4, **STYLE[c["outcome"]])
ax.set_ylabel(MEASURE_LABEL, color=INK2, fontsize=9)
ax.set_title("(a) outcome of each case", color=INK, fontsize=10, loc="left")
ax.legend(
    handles=[
        Line2D([], [], color=GROW, marker="o", ls="", label=f"grew (rms ratio > {args.grow:g})"),
        Line2D([], [], color=DECAY, marker="o", ls="", label=f"decayed (< {args.decay:g})"),
        Line2D([], [], color=MUTED, marker="o", mfc="none", ls="", label="undecided"),
    ],
    frameon=False,
    fontsize=7.5,
    labelcolor=INK2,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.13),
    ncol=3,
)


def threshold_panel(ax, scale, ylabel, title):
    handles, per_series = [], {}
    for k, label in enumerate(series):
        col = SERIES[k]
        rows = [r for r in table if r["series"] == label]
        for r in rows:
            s, X = scale(r), r["axis"]
            if r["kind"] in ("bracket", "nonmonotone") and np.isfinite(r["amp_lo"]):
                ax.plot([X, X], [s * r["amp_lo"], s * r["amp_hi"]], color=col, lw=1.6)
            if r["kind"] == "bracket":
                ax.plot(X, s * r["amp_c"], "o", ms=6, color=col)
            elif r["kind"] == "nonmonotone":
                ax.plot(X, s * r["amp_hi"], "x", ms=7, color=col)
            elif r["kind"] == "below":
                ax.plot(X, s * r["amp_hi"], "v", ms=7, color=col, mfc="none")
            elif r["kind"] == "above":
                ax.plot(X, s * r["amp_lo"], "^", ms=7, color=col, mfc="none")
        ok = sorted((r for r in rows if r["kind"] == "bracket"), key=lambda r: r["axis"])
        ax.plot([r["axis"] for r in ok], [scale(r) * r["amp_c"] for r in ok], "-", color=col, lw=1, alpha=0.6)
        b, se, _, n = fit(rows, scale)
        per_series[label] = (b, se, n)
        handles.append(Line2D([], [], color=col, lw=1.6, marker="o", label=f"{label}: {exponent_text(b, se, n)}"))
    b, se, cen, n = fit(table, scale)
    if cen is not None:
        A = np.array([r["axis"] for r in table])
        xl = np.geomspace(A.min(), A.max(), 50)
        line = lambda slope: np.exp(cen[1] + slope * (np.log(xl) - cen[0]))
        handles.append(ax.plot(xl, line(b), "-", color=INK2, lw=1.2, label=f"pooled fit: {exponent_text(b, se, n)}")[0])
        handles.append(ax.plot(xl, line(args.ref_slope), ":", color=MUTED, lw=1.3, label=f"slope {args.ref_slope:g} (reference)")[0])
    handles += [
        Line2D([], [], color=INK2, marker="v", mfc="none", ls="", label="below smallest amp (all grew)"),
        Line2D([], [], color=INK2, marker="^", mfc="none", ls="", label="above largest amp (none grew)"),
    ]
    if any(r["kind"] == "nonmonotone" for r in table):
        handles.append(Line2D([], [], color=INK2, marker="x", ls="", label="non-monotone (not fitted)"))
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.legend(handles=handles, frameon=False, fontsize=6.5, labelcolor=INK2, loc="best")
    return (b, se, n), per_series


fits = {
    "absolute": threshold_panel(axes[1], lambda r: 1.0, f"threshold {SYM}_c", "(b) threshold amplitude"),
    "relative to N1_base": threshold_panel(
        axes[2], lambda r: r["G"] / r["N1_base"], f"{SYM}_c · G / N₁,base", "(c) threshold relative to base N₁"
    ),
}

note = (
    f"Bars: bracket between the largest decayed and the smallest grown {SYM}; dots: geometric mean. "
    f"Undecided cases (ratio between {args.decay:g} and {args.grow:g}) are left out of the brackets."
)
if args.fit_range:
    note += f" Fits over {axis} in [{args.fit_range[0]:g}, {args.fit_range[1]:g}]."
fig.text(0.01, 0.005, note, fontsize=6.5, color=MUTED, wrap=True)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(args.out, facecolor=SURFACE)
print("wrote", args.out, "and", csv_path)
if skipped:
    print(f"\nskipped {len(skipped)} cases:")
    for s in skipped:
        print("  " + s)

print(f"\n{'series':<40} {'x':>14} {axis:>9} {'kind':<12} {'amp_lo':>9} {'amp_hi':>9} {'amp_c':>9} undec.")
for r in table:
    print(
        f"{r['series'][:40]:<40} {r['x_name'] + '=' + format(r['x'], '.3g'):>14} {r['axis']:9.3g} "
        f"{str(r['kind']):<12} {r['amp_lo']:9.3g} {r['amp_hi']:9.3g} {r['amp_c']:9.3g} {r['n_undecided']:>5}"
    )
for name, ((b, se, n), per) in fits.items():
    print(f"\namp_c ({name}) vs {axis}, pooled: {exponent_text(b, se, n)}")
    for label, v in per.items():
        print(f"  {label}: {exponent_text(*v)}")
