"""Figure of a newton_kr result: the exact edge state, its unstable direction, and the
Floquet multipliers.

  python newton_figure.py newton_Z50 [--out newton_Z50.png] [--field stretch]

(a) xx stress fluctuation of the converged state, (b) xx part of the unstable eigenvector
that is not a translation (sign arbitrary). With --field stretch, (a) is the chain stretch
fluctuation lambda - <lambda>, lambda = sqrt(tr C / 3), and (b) its linearisation
delta lambda = delta tr C / (6 lambda) along the eigenvector (default output newton_stretch.png).
Both at a KR period boundary, tiled in physical
space with the cell outline centred on the stagnation point; (c) multipliers mu in the
complex plane with the unit circle (outside = unstable) and the two translation values
e^(+-eps_p).
"""

import argparse
import csv
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from kr_solver import KRSolver
from newton_kr import load_source
from viz_common import DIVERGING, GRID, INK, INK2, MUTED, SERIES, SURFACE, TiledField, cell_outline, style_axes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--out", default=None)
    ap.add_argument("--field", choices=["txx", "stretch"], default="txx",
                    help="txx: xx stress fluctuation (default); stretch: chain stretch lambda = sqrt(tr C / 3)")
    args = ap.parse_args()
    cfg = json.load(open(os.path.join(args.folder, "config.json")))
    d = np.load(os.path.join(args.folder, "newton_state.npz"))
    eig = list(csv.DictReader(open(os.path.join(args.folder, "eigen.csv"))))
    eig = [{k: float(v) for k, v in e.items()} for e in eig]
    _, _, p, steps, _, _, _ = load_source(cfg["newton"]["src"])
    s = KRSolver(p, steps)
    A = s.lattice(0.0)
    eps_p = s.lat.eps_p

    x = d["C"]
    lam = np.sqrt((x[0] + x[2] + x[3]) / 3)  # components xx, xy, yy, zz
    if args.field == "stretch":
        f0, label = lam - lam.mean(), "chain stretch fluctuation λ − ⟨λ⟩"
    else:
        f0, label = x[0] - x[0].mean(), "xx stress fluctuation"
    shape = [i for i, e in enumerate(eig[: len(d["eigvecs"])]) if e["abs"] > 1 and e["transl"] < 0.5]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), facecolor=SURFACE,
                            gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
    L = 0.75 * p.Lbox
    window = (-L, L, -L, L)
    panels = [(axs[0], f0, f"(a) edge state: {label}")]
    if shape:
        i = shape[0]
        w = d["eigvecs"][i]
        w = w.real if abs(w.real).max() >= abs(w.imag).max() else w.imag
        u = (w[0] + w[2] + w[3]) / (6 * lam) if args.field == "stretch" else w[0]
        u = u - u.mean()
        panels.append((axs[1], u / np.abs(u).max(),
                       f"(b) unstable direction, mu = {eig[i]['abs']:.3f}\n({eig[i]['rate_per_strain']:+.3f} per unit strain)"))
    for ax, f, title in panels:
        style_axes(ax)
        v = np.abs(f).max()
        im = TiledField(ax, window, cmap=DIVERGING, vmin=-v, vmax=v)
        im.draw(f, A)
        c = cell_outline(A)
        ax.plot(c[0], c[1], color=INK2, lw=1)
        ax.plot(0, 0, "+", color=INK, ms=8, mew=1.5)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        fig.colorbar(im.images[0], ax=ax, shrink=0.8)
    if not shape:
        axs[1].axis("off")

    ax = axs[2]
    ax.set_facecolor(SURFACE)
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color=MUTED, lw=1)
    re, im_ = np.array([e["re"] for e in eig]), np.array([e["im"] for e in eig])
    tr = np.array([e["transl"] for e in eig]) >= 0.5
    ax.scatter(re[~tr], im_[~tr], s=36, color=SERIES[0], label="shape modes", zorder=3,
               edgecolor=SURFACE, linewidth=1)
    ax.scatter(re[tr], im_[tr], s=46, marker="s", color=SERIES[1], label="translation modes", zorder=3,
               edgecolor=SURFACE, linewidth=1)
    for m_ in (np.exp(eps_p), np.exp(-eps_p)):
        ax.plot(m_, 0, "x", color=INK2, ms=9, mew=1.2)
    ax.text(np.exp(eps_p), -0.25, r"$e^{\epsilon_p}$", ha="center", color=INK2, fontsize=9)
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    ax.set_aspect("equal")
    ax.set_xlabel("Re mu", color=INK2)
    ax.set_ylabel("Im mu", color=INK2)
    ax.set_title("(c) Floquet multipliers per KR period\n(outside the circle: unstable)", color=INK,
                 fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.tick_params(colors=INK2)
    fig.suptitle(f"Exact edge state: Wi_d = {p.eps_dot * p.lam:g}, Wi_R = {p.eps_dot * p.tau_R:.3g}, "
                 f"residual {float(d['residual']):.1e}", color=INK, fontsize=11)
    fig.tight_layout()
    out = args.out or os.path.join(args.folder, "newton.png" if args.field == "txx" else "newton_stretch.png")
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
