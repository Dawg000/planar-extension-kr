"""Box-size dependence of the saturated structure at Z = 50, eps_dot = 10, D = 0.0075.

Reads the outputs of coarsening_kr.py and stress_kr.py run on the same four cases:
  python coarsening_kr.py coarsen_box0.5:0 z50_jdp_params_D_sweep:12 coarsen_box2:0 coarsen_box4:0 --out coarsen_box4.png
  python stress_kr.py     coarsen_box0.5:0 z50_jdp_params_D_sweep:12 coarsen_box2:0 coarsen_box4:0 --out stress_box4.png
  python box_scaling_figure.py coarsen_box4.csv stress_box4.csv --out box_scaling.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

from viz_common import GRID, MUTED, SURFACE

CASES = ["coarsen_box0.5:0", "z50_jdp_params_D_sweep:12", "coarsen_box2:0", "coarsen_box4:0"]
LBOX = np.array([0.5, 1, 2, 4])
RAMP = ["#9ec5f0", "#5a9be6", "#2c6fc4", "#123f80"]  # one hue, light -> dark with Lbox


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coarsening_csv")
    ap.add_argument("stress_csv")
    ap.add_argument("--out", default="box_scaling.png")
    a = ap.parse_args()
    c, s = pd.read_csv(a.coarsening_csv), pd.read_csv(a.stress_csv)
    c["case"] = c.case.str.split("/").str[-1]
    s["case"] = s.case.str.split("/").str[-1]

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), facecolor=SURFACE,
                           gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    Lm, lg = [], []
    for cs, L, col in zip(CASES, LBOX, RAMP):
        d = c[c.case == cs]
        ax[0].plot(d.strain, d.L_mean, color=col, lw=1.5, label=f"Lbox {L:g}")
        w = d[d.in_window]
        Lm.append(w.L_mean.mean())
        lg.append(w.l_grad.mean())
    Lm, lg = np.array(Lm), np.array(lg)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("Hencky strain ε")
    ax[0].set_ylabel("L_mean (physical length)")
    ax[0].set_title("(a) structure size against strain", loc="left", fontsize=10)
    ax[0].legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))

    x = np.geomspace(0.4, 5, 50)
    ld = np.sqrt(0.0075 / 10)
    ax[1].plot(LBOX, Lm, "o-", color="#2c6fc4", ms=8, lw=2, label="L_mean")
    ax[1].plot(LBOX, lg, "s-", color="#d9622b", ms=8, lw=2, label="l_grad")
    ax[1].plot(x, 2.2 * np.sqrt(ld * x), "--", color=MUTED, lw=1.2, label="2.2·√(√(D/ε̇)·Lbox)")
    ax[1].set_yscale("log")
    ax[1].set_title("(b) window means against box size", loc="left", fontsize=10)
    ax[1].legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))

    r = np.array([s[s.case == cs].ratio.iloc[0] for cs in CASES])
    ax[2].plot(LBOX, r, "o-", color="#2c6fc4", ms=8, lw=2)
    ax[2].axhline(1, color=MUTED, lw=1, ls=":")
    ax[2].set_ylim(0.7, 1.02)
    ax[2].set_ylabel("⟨N1⟩ saturated / homogeneous")
    ax[2].set_title("(c) tensile stress ratio", loc="left", fontsize=10)

    for i, axi in enumerate(ax):
        if i:
            axi.set_xscale("log")
            axi.set_xticks(LBOX)
            axi.set_xticklabels(["0.5", "1", "2", "4"])
            axi.xaxis.set_minor_formatter(NullFormatter())
            axi.set_xlabel("Lbox")
        axi.set_facecolor(SURFACE)
        axi.grid(color=GRID, lw=0.6)
        for k in ("top", "right"):
            axi.spines[k].set_visible(False)
    fig.text(0.01, 0.005, "Z = 50, ε̇ = 10, D = 0.0075, dx = 1/128 in every box; window means "
             "over each run's saturated window.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(a.out, dpi=130, facecolor=SURFACE)
    out = pd.DataFrame(dict(Lbox=LBOX, L_mean=Lm, l_grad=lg, stress_ratio=r))
    out.to_csv(a.out.rsplit(".", 1)[0] + ".csv", index=False)
    print(out.round(4).to_string(index=False))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
