"""Two figures for the overview talk, from runs already in this folder.

  python talk_extra_figures.py            # writes talk_figures/ridge_in_action.png
                                          # and talk_figures/lifetimes_past_fold.png
  python talk_extra_figures.py --out DIR  # somewhere else

ridge_in_action.png: two kicks either side of the threshold (viz_B_straddle_464, cases 0 and 1)
and the bisection edge trajectory (edge_464), all from the same initial noise at Wi_d 4.64,
Wi_R 0.025. Left: rms against strain; right: tau_xx snapshots, each scaled to its own maximum.

lifetimes_past_fold.png: structured states at eps_dot = 10 continued past the fold
(life_Z50_all.csv from lifetime_kr.py). Left: Kaplan-Meier survival for four Wi_R values on a
log scale; right: every run's decay strain with medians, and the fold bracket.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE))  # viz_common.py sits next to this script
from viz_common import DIVERGING, TiledField
ED = 4.64
FOLD = (0.125, 0.13)
STYLE = {"font.size": 26, "axes.labelsize": 26, "axes.titlesize": 22, "xtick.labelsize": 20, "ytick.labelsize": 20,
         "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out"}


def ridge_in_action(out):
    runs = [("smaller kick", "#2a78d6", "viz_B_straddle_464", 0, "-"),
            ("edge trajectory", "#1b1f24", "edge_464", 0, "--"),
            ("larger kick", "#eb6834", "viz_B_straddle_464", 1, "-")]
    strains = [0.5, 1.5, 3.0, 6.0]
    fig = plt.figure(figsize=(13.33, 7.5))
    gs = fig.add_gridspec(3, 5, width_ratios=[2.5, 1, 1, 1, 1], wspace=0.08, hspace=0.1,
                          top=0.84, bottom=0.13, left=0.09, right=0.985)
    ax = fig.add_subplot(gs[:, 0])
    for _, col, folder, case, ls in runs:
        d = np.load(HERE / folder / "series" / f"case_{case:04d}.npz")
        ax.semilogy(d["t"] * ED, d["rms"], color=col, lw=3, ls=ls)
    ax.axvspan(0, 1.6, color="#8a8f98", alpha=0.15, lw=0)  # both kicks within x2 of the edge up to strain 1.6
    ax.text(0.2, 0.06, "alike to\nstrain 1.6", ha="left", va="center", fontsize=20, color="#4a5060")
    ax.text(6.0, 1.3, "larger kick", color="#eb6834", fontsize=22, va="center")
    ax.text(4.6, 1.3e-2, "edge trajectory", color="#1b1f24", fontsize=22, va="center")
    ax.text(6.3, 3e-4, "smaller kick", color="#2a78d6", fontsize=22, va="center")
    ax.set_xlim(0, 12); ax.set_ylim(1e-6, 4); ax.set_xticks([0, 4, 8, 12]); ax.set_yticks([1e-6, 1e-4, 1e-2, 1])
    ax.set_xlabel("strain ε̇t"); ax.set_ylabel("disturbance size (rms)")
    fig.text(0.09, 0.94, "Kicks either side of the threshold follow the edge state, then part (Wi_d 4.64, Wi_R 0.025)",
             ha="left", va="center", fontsize=22)
    for r, (_, col, folder, case, _) in enumerate(runs):
        d = np.load(HERE / folder / "fields" / f"case_{case:04d}.npz")
        st = d["t"] * ED
        for c, target in enumerate(strains):
            a = fig.add_subplot(gs[r, c + 1]); a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
            for sp in a.spines.values():
                sp.set_visible(True); sp.set_color(col); sp.set_linewidth(3)
            f = int(np.argmin(np.abs(st - target)))
            fld = d["dC"][f][0].astype(float); v = np.abs(fld).max()
            TiledField(a, (-0.6, 0.6, -0.6, 0.6), cmap=DIVERGING, vmin=-v, vmax=v).draw(fld, d["lattice"][f])
            if r == 0:
                a.set_title(f"strain {target:g}", loc="center", fontsize=22)
    fig.savefig(out / "ridge_in_action.png", dpi=150)
    plt.close(fig)


def km(t, e):
    """Kaplan-Meier survival steps (times, survival) for times t with events e (False = censored)."""
    o = np.argsort(t); t, e = t[o], e[o]
    S, ts, Ss = 1.0, [0.0], [1.0]
    for i, (ti, ei) in enumerate(zip(t, e)):
        if ei:
            S *= 1 - 1 / (len(t) - i); ts.append(ti); Ss.append(S)
    return np.array(ts), np.array(Ss)


def lifetimes_past_fold(out):
    L = pd.read_csv(HERE / "life_Z50_all.csv")
    L["WiR"] = (L.tau_R * 10).round(4)  # eps_dot = 10
    vals = sorted(L.WiR.unique())
    past = [w for w in vals if w > FOLD[1]]
    cols = {w: cm.viridis(0.85 - 0.75 * i / (len(past) - 1)) for i, w in enumerate(past)}
    cols[0.12] = "#8a8f98"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.33, 7.5), gridspec_kw=dict(
        width_ratios=[1.25, 1], wspace=0.32, left=0.09, right=0.98, top=0.84, bottom=0.14))
    for w in (0.12, 0.135, 0.15, 0.18):
        g = L[L.WiR == w]
        t = np.where(g.tipped, g.tip_strain, g.strain_end).astype(float); e = g.tipped.values.astype(bool)
        ts, Ss = km(t, e)
        xs = np.append(np.repeat(ts, 2)[1:], t.max())
        ys = np.clip(np.append(np.repeat(Ss, 2)[:-1], Ss[-1]), 0.02, 1)
        a1.plot(xs, ys, color=cols[w], lw=3.5, ls="--" if w == 0.12 else "-")
    a1.set_yscale("log"); a1.set_ylim(0.03, 1.3); a1.set_xlim(0, 102)
    a1.set_yticks([0.05, 0.1, 0.2, 0.5, 1]); a1.set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1"])
    a1.set_xlabel("strain after the change"); a1.set_ylabel("fraction still structured")
    a1.text(98, 0.75, "Wi_R 0.12 (19/20 last)", fontsize=20, color="#4a5060", ha="right")
    a1.text(68, 0.14, "0.135", fontsize=20, color=cols[0.135])
    a1.text(34, 0.06, "0.15", fontsize=20, color=cols[0.15])
    a1.text(11.5, 0.5, "0.18", fontsize=20, color=cols[0.18])
    for w in vals:
        g = L[L.WiR == w]; dec = g[g.tipped].tip_strain.values
        x = np.full(len(dec), w) + np.random.default_rng(int(w * 1e4)).uniform(-0.0015, 0.0015, len(dec))
        a2.plot(x, dec, "o", color=cols[w], ms=8, alpha=0.75, mec="none")
        if len(dec) >= len(g) / 2:
            a2.plot([w - 0.003, w + 0.003], [np.median(dec)] * 2, color="#1b1f24", lw=3)
    a2.annotate("", xy=(0.12, 125), xytext=(0.12, 96), arrowprops=dict(arrowstyle="-|>", color="#8a8f98", lw=2.5))
    a2.text(0.133, 108, "19 of 20 still\nstructured at 100", fontsize=20, color="#4a5060", va="center")
    a2.axvspan(*FOLD, color="#eb6834", alpha=0.18, lw=0)
    a2.text(sum(FOLD) / 2, 2, "fold", fontsize=20, color="#c2410c", ha="center", va="bottom")
    a2.set_xlim(0.114, 0.186); a2.set_ylim(0, 130); a2.set_xticks([0.12, 0.14, 0.16, 0.18])
    a2.set_xlabel("Wi_R"); a2.set_ylabel("strain when structure decays")
    fig.text(0.09, 0.94, "Past the fold the structured state lives on as a transient (ε̇ = 10)",
             ha="left", va="center", fontsize=22)
    fig.savefig(out / "lifetimes_past_fold.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "talk_figures"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    ridge_in_action(out)
    lifetimes_past_fold(out)
    print("wrote", out / "ridge_in_action.png", "and", out / "lifetimes_past_fold.png")


if __name__ == "__main__":
    main()
