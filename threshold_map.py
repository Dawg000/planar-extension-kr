"""Map of the threshold amplitude over the (Wi_d, Wi_R) plane, from any number of sweep_kr.py
or threshold_search.py folders that vary amp.

  python threshold_map.py DIR [DIR ...] [--out threshold_map.png] [--where N=128 ...]
      [--grow 2] [--decay 0.5] [--amp-measure amp|rms_initial] [--max-edge 0.5]
      [--levels -7 -1] [--labels]

Every case is placed at Wi_d = eps_dot * lam and Wi_R = eps_dot * tau_R. Cases are grouped by
folder and point (equal Wi_d and Wi_R to 3 significant figures), and each group is bracketed
as in amp_threshold.py: a case grew if rms_final / rms_initial > --grow, decayed if
< --decay, undecided otherwise (left out); amp_c is the geometric mean of the largest
decayed and the smallest grown amp. Brackets of the same point from several folders
(seeds) are pooled: the geometric mean of their amp_c, with the spread in the .csv.

Markers: filled circles coloured by log10 amp_c (darker = easier to destabilise);
hollow downward triangles where every amp grew (amp_c below the smallest amp tried: if
that amp is tiny, a candidate for linear instability, check its series); hollow upward
triangles where none grew (amp_c above the largest amp tried); crosses where the outcome
was not monotone in amp. Contours of log10 amp_c are drawn on a triangulation of the
bracketed points in log coordinates; triangles with an edge longer than --max-edge decades
are dropped, so the contours do not bridge regions with no data.

Folders must agree on every model parameter except eps_dot, tau_R (and amp): the script
stops and lists the ones that differ. Use --where NAME=VALUE (repeatable) to keep only
cases with that value, e.g. --where N=128 for a folder that also has N = 256 runs.
Writes the pooled points to a .csv next to --out.
"""

import argparse
import csv
import dataclasses
import json
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.tri import Triangulation

from kr_solver import Params
from viz_common import INK, INK2, MUTED, SURFACE
from viz_sweep import style_plot

ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
ap.add_argument("dirs", nargs="+")
ap.add_argument("--out", default="threshold_map.png")
ap.add_argument("--where", action="append", default=[], metavar="NAME=VALUE")
ap.add_argument("--grow", type=float, default=2.0)
ap.add_argument("--decay", type=float, default=0.5)
ap.add_argument("--amp-measure", choices=("amp", "rms_initial"), default="amp")
ap.add_argument("--max-edge", type=float, default=0.5, help="decades (log10 units)")
ap.add_argument("--levels", type=int, nargs=2, metavar=("LO", "HI"), help="log10 range of contours")
ap.add_argument("--labels", action="store_true", help="print amp_c next to each point")
args = ap.parse_args()

DEFAULTS = {f.name: f.default for f in dataclasses.fields(Params)}
SKIP = ("error", "no_steady_state", "blew_up", "exceeded_L_max")
FREE = {"eps_dot", "tau_R", "amp", "model"}  # allowed to differ between cases
# sequential ramp, light to dark: darker = smaller threshold
SEQ = LinearSegmentedColormap.from_list("seq", ["#0b2a52", "#174f96", "#2a78d6", "#6ea3e6", "#cfe0f5"])


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


where = {}
for item in args.where:
    k, _, v = item.partition("=")
    where[k] = num(v)

cases, skipped = [], defaultdict(int)
for d in args.dirs:
    cfg = json.load(open(os.path.join(d, "config.json")))
    if "amp" not in cfg["sweeps"]:
        raise SystemExit(f"{d}: amp is not swept")
    for r in csv.DictReader(open(os.path.join(d, "results.csv"))):
        p = {**DEFAULTS, **cfg["fixed"], **{k: num(v) for k, v in r.items()}}
        if any(str(p.get(k)) != str(v) and p.get(k) != v for k, v in where.items()):
            continue
        if r["status"].startswith(SKIP):
            skipped[r["status"].split(":")[0]] += 1
            continue
        ratio = float(r["rms_final"]) / float(r["rms_initial"])
        p.update(
            folder=d,
            _amp=float(p[args.amp_measure]),
            outcome="grew" if ratio > args.grow else "decayed" if ratio < args.decay else "undecided",
            Wi_d=float(p["eps_dot"]) * float(p["lam"]),
            Wi_R=float(p["eps_dot"]) * float(p["tau_R"]),
        )
        cases.append(p)
if not cases:
    raise SystemExit("no cases left (check --where)")

# every model parameter other than eps_dot and tau_R must agree across the cases
params = [f.name for f in dataclasses.fields(Params) if f.name not in FREE]
differ = {k: sorted({str(c.get(k)) for c in cases}) for k in params}
differ = {k: v for k, v in differ.items() if len(v) > 1}
if differ:
    raise SystemExit(
        "cases differ in "
        + "; ".join(f"{k}: {', '.join(v)}" for k, v in differ.items())
        + " (select one value with --where NAME=VALUE)"
    )
strains = sorted({json.load(open(os.path.join(d, "config.json")))["strain"] for d in args.dirs})


def bracket(rows):
    """(kind, lo, hi) as in amp_threshold.py."""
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


def key(c):
    return (float(f"{c['Wi_d']:.3g}"), float(f"{c['Wi_R']:.3g}"))


groups = defaultdict(list)
for c in cases:
    groups[(key(c), c["folder"])].append(c)
per_point = defaultdict(list)
for (k, folder), rows in groups.items():
    per_point[k].append((folder, *bracket(rows)))

points = []
for (wd, wr), brs in sorted(per_point.items()):
    kinds = {b[1] for b in brs}
    ok = [b for b in brs if b[1] == "bracket"]
    if ok:  # pool the seeds that bracketed it
        lc = [0.5 * (math.log10(b[2]) + math.log10(b[3])) for b in ok]
        kind, value = "bracket", 10 ** float(np.mean(lc))
        spread = 10 ** (max(lc) - min(lc)) if len(lc) > 1 else math.nan
    elif "nonmonotone" in kinds:
        kind, value, spread = "nonmonotone", math.nan, math.nan
    elif "below" in kinds:  # tightest upper bound
        kind, value, spread = "below", min(b[3] for b in brs if b[1] == "below"), math.nan
    elif "above" in kinds:  # tightest lower bound
        kind, value, spread = "above", max(b[2] for b in brs if b[1] == "above"), math.nan
    else:
        continue
    points.append(dict(Wi_d=wd, Wi_R=wr, Z=wd / (3 * wr), kind=kind, amp_c=value,
                       seed_spread=spread, n_folders=len(brs), n_bracketed=len(ok),
                       mixed=len(kinds) > 1))

csv_path = os.path.splitext(args.out)[0] + ".csv"
with open(csv_path, "w", newline="") as f:
    w = csv.DictWriter(f, list(points[0]))
    w.writeheader()
    w.writerows(points)

# --- figure (log10 coordinates, ticks labelled with the values) ----------------------
br = [p for p in points if p["kind"] == "bracket"]
L = lambda v: math.log10(v)
lc = np.array([L(p["amp_c"]) for p in br])
lo_lev, hi_lev = args.levels or (math.floor(lc.min()), math.ceil(lc.max()))
norm = matplotlib.colors.Normalize(lo_lev, hi_lev)

fig, ax = plt.subplots(figsize=(8, 6.2), dpi=150)
fig.patch.set_facecolor(SURFACE)
style_plot(ax)
if len(br) >= 3:
    x = np.array([L(p["Wi_d"]) for p in br])
    y = np.array([L(p["Wi_R"]) for p in br])
    tri = Triangulation(x, y)
    e = np.array([[np.hypot(x[a] - x[b], y[a] - y[b]) for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))] for t in tri.triangles])
    tri.set_mask(e.max(axis=1) > args.max_edge)
    if (~tri.mask).any():
        levels = np.arange(lo_lev, hi_lev + 1)
        cs = ax.tricontour(tri, lc, levels=levels, colors=MUTED, linewidths=0.9, linestyles="solid")
        ax.clabel(cs, fmt=lambda v: f"10^{v:.0f}", fontsize=7, colors=INK2)
sc = ax.scatter([L(p["Wi_d"]) for p in br], [L(p["Wi_R"]) for p in br], c=lc, cmap=SEQ, norm=norm,
                s=46, edgecolors=SURFACE, linewidths=1.2, zorder=3)
for p in points:
    X, Y = L(p["Wi_d"]), L(p["Wi_R"])
    if p["kind"] == "below":
        ax.plot(X, Y, "v", ms=8, mfc="none", mec=INK, mew=1.3, zorder=3)
    elif p["kind"] == "above":
        ax.plot(X, Y, "^", ms=8, mfc="none", mec=MUTED, mew=1.3, zorder=3)
    elif p["kind"] == "nonmonotone":
        ax.plot(X, Y, "x", ms=8, color=INK, zorder=3)
    if args.labels and p["kind"] == "bracket":
        ax.annotate(f"{p['amp_c']:.1e}", (X, Y), xytext=(4, 3), textcoords="offset points", fontsize=6, color=INK2)
cb = fig.colorbar(sc, ax=ax, pad=0.02)
cb.set_label("log₁₀ threshold " + ("amp_c" if args.amp_measure == "amp" else "rms₀,c"), color=INK2, fontsize=9)
cb.ax.tick_params(colors=MUTED, labelsize=8)
cb.outline.set_visible(False)


def log_ticks(axis, vals):
    lo, hi = min(vals), max(vals)
    ticks = [m * 10.0**k for k in range(math.floor(L(lo)) - 1, math.ceil(L(hi)) + 1) for m in (1, 2, 5)]
    ticks = [t for t in ticks if lo / 1.3 <= t <= hi * 1.3]
    axis.set_ticks([L(t) for t in ticks])
    axis.set_ticklabels([f"{t:g}" for t in ticks])


log_ticks(ax.xaxis, [p["Wi_d"] for p in points])
log_ticks(ax.yaxis, [p["Wi_R"] for p in points])
for setlim, k in ((ax.set_xlim, "Wi_d"), (ax.set_ylim, "Wi_R")):  # room for edge markers
    v = [L(p[k]) for p in points]
    setlim(min(v) - 0.06, max(v) + 0.06)
ax.set_xlabel("Wi_d = ε̇ λ", color=INK2, fontsize=9)
ax.set_ylabel("Wi_R = ε̇ τ_R", color=INK2, fontsize=9)
ax.set_title("Threshold amplitude of the initial noise", color=INK, fontsize=10, loc="left")
ax.legend(
    handles=[
        Line2D([], [], marker="o", ls="", color="#2a78d6", label="bracketed (colour = amp_c)"),
        Line2D([], [], marker="v", ls="", mfc="none", mec=INK, label="all grew: amp_c below smallest amp"),
        Line2D([], [], marker="^", ls="", mfc="none", mec=MUTED, label="none grew: amp_c above largest amp"),
    ],
    frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper left",
)
first = cases[0]
fig.text(
    0.01, 0.005,
    f"{first['model']}, N = {first['N']:g}, D = {first['D']:g}, β = {first.get('beta', '?')}, η_s = {first['eta_s']:g}; "
    f"{len(cases)} cases from {len(args.dirs)} folders (strain {', '.join(f'{s:g}' for s in strains)}); "
    f"seeds pooled by geometric mean. Contours: log₁₀ amp_c, linear on a triangulation in log coordinates.",
    fontsize=6.5, color=MUTED, wrap=True,
)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(args.out, facecolor=SURFACE)

print(f"wrote {args.out} and {csv_path}: {len(points)} points, {len(br)} bracketed")
if skipped:
    print("skipped: " + ", ".join(f"{n} {k}" for k, n in skipped.items()))
if len(strains) > 1:
    print(f"note: folders ran to different strains ({strains}); a slow case may count as undecided in a short run")
mixed = [p for p in points if p["mixed"]]
for p in mixed:
    print(f"note: Wi_d={p['Wi_d']:g}, Wi_R={p['Wi_R']:g}: folders disagree on the kind of result")
wide = [p for p in br if p["seed_spread"] > 3]
for p in wide:
    print(f"note: Wi_d={p['Wi_d']:g}, Wi_R={p['Wi_R']:g}: seeds spread x{p['seed_spread']:.1f}")
