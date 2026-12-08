"""Map of the subcritical region in (Wi_d, Wi_R): linear onset (tongue), end of the structured
branch (fold), and where edge states were tracked. Numbers are copied from VALIDATION_LOG.md
(main results 1, 14 and 16); update the tables below as points are added.

  python region_figure.py --out region_map.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from viz_common import GRID, INK, INK2, MUTED, SURFACE

# linear onset: Wi_d, lower and upper bracket of Wi_R,c (gain_onset_map, onset_*)
ONSET = [(2.69, 0.004, 0.00456), (3.62, 0.0059, 0.0068), (4.88, 0.0068, 0.0077),
         (6.56, 0.0068, 0.0077), (8.83, 0.004, 0.00456)]
ONSET_BELOW = [2.0, 11.9, 16.0]  # Wi_R,c < 0.004 (bottom of the map)
# fold: Wi_d, largest Wi_R where the structured state survived, smallest where it decayed
FOLD = [(2.15, 0.05, 0.055), (4.64, 0.08, 0.09), (6.8, 0.105, 0.115), (10.0, 0.125, 0.13),
        (14.7, 0.13, 0.14)]
# saturated (structured) state followed by continuation: survived / decayed
# (branch_lowWid: fixed tau_R = 0.011628, eps_dot 1.8 -> 1.0; branch_215_down: Wi_d 2.15)
SURVIVED = [(1.25, 0.0145), (1.5, 0.0174), (1.8, 0.0209)] + [(2.15, w) for w in (0.0044, 0.0062, 0.0088, 0.0125, 0.0177)]
DECAYED = [(1.0, 0.0116)]
# edge states tracked (Wi_d, Wi_R)
EDGES = [(4.64, w) for w in (0.0084, 0.009, 0.010, 0.0125, 0.0177, 0.025, 0.035, 0.05, 0.06, 0.07)] + \
        [(10.0, w) for w in (0.04, 0.0667, 0.08, 0.10, 0.12)] + [(6.8, 0.0125), (2.15, 0.025), (3.16, 0.025), (10.0, 0.025)]

TONGUE = "#9ec5f0"
BISTABLE = "#f6d2c0"
FOLD_C = "#c2410c"
ONSET_C = "#1d4ed8"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="region_map.png")
    a = ap.parse_args()
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    lo = 0.003
    ow = [2.2, 2.69, 3.62, 4.88, 6.56, 8.83, 10.5]
    oc = [lo, 0.0043, 0.0064, 0.0073, 0.0073, 0.0043, lo]  # bracket mid-points, closed at the map floor
    fw = [f[0] for f in FOLD]
    fc = [np.sqrt(f[1] * f[2]) for f in FOLD]
    wd = np.geomspace(FOLD[0][0], FOLD[-1][0], 200)  # fill only where the fold is measured
    fold_i = np.exp(np.interp(np.log(wd), np.log(fw), np.log(fc)))
    ons_i = np.exp(np.interp(np.log(wd), np.log(ow), np.log(oc), left=np.log(lo), right=np.log(lo)))
    ax.fill_between(wd, ons_i, fold_i, color=BISTABLE, lw=0, label="bistable: homogeneous and structured")
    ax.fill_between(wd, lo, ons_i, color=TONGUE, lw=0, label="homogeneous linearly unstable (tongue)")
    for w, l, h in ONSET:
        ax.plot([w, w], [l, h], color=ONSET_C, lw=2.2)
    ax.plot(ow[1:-1], oc[1:-1], color=ONSET_C, lw=1, ls="--")
    for w, l, h in FOLD:
        ax.plot([w, w], [l, h], color=FOLD_C, lw=2.2)
    ax.plot(fw, fc, color=FOLD_C, lw=1, ls="--")
    sw, sr = zip(*SURVIVED)
    ax.plot(sw, sr, "s", ms=4.5, color=FOLD_C, mec=SURFACE, mew=0.8, label="structured state survives (continuation)")
    dw, dr = zip(*DECAYED)
    ax.plot(dw, dr, "x", ms=7, color=FOLD_C, mew=1.6, label="structured state decays")
    ew, er = zip(*EDGES)
    ax.plot(ew, er, "o", ms=4.5, mfc=SURFACE, mec=INK, mew=1, label="edge state tracked")
    ax.text(3.0, 0.11, "homogeneous only", color=INK2, fontsize=9)
    ax.text(11.5, 0.21, "fold\n(end of structured branch)", color=FOLD_C, fontsize=8, ha="center")
    ax.text(5.6, 0.0042, "linear onset", color=ONSET_C, fontsize=8, ha="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.9, 16)
    ax.set_ylim(lo, 0.3)
    ax.set_xticks([1, 1.5, 2, 3, 5, 7, 10, 15])
    ax.set_xticklabels(["1", "1.5", "2", "3", "5", "7", "10", "15"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Wi_d = ε̇τ_d", color=INK2, fontsize=9)
    ax.set_ylabel("Wi_R = ε̇τ_R", color=INK2, fontsize=9)
    ax.grid(color=GRID, lw=0.6, which="both")
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    fig.text(0.01, 0.005, "Bars: brackets from runs (onset: small-amplitude growth; fold: saturated continuation and "
             "lifetimes). Onset < 0.004 at Wi_d 2.0, 11.9, 16.\nShading only between measured folds. Below Wi_d 2.15 the structured state was followed at fixed τ_R (Z ≈ 29): it survives to Wi_d 1.25 and decays at 1.0.\nStandard parameters, N = 128.",
             fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(a.out, facecolor=SURFACE)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
