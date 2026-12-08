"""Threshold amplitude against Wi at fixed Z, and the Wi dependence of the threshold law.

(a) A_c against Wi, one curve per Z.
(b) A_c * Gamma^p against Wi (p fitted). If A_c = c Gamma^-p f(Wi), the points from all Z
    collapse onto f(Wi); the line is the fitted power law c Wi^q.

Data: threshold_law_Wi.csv (columns Z, Wi, Ac, G); Ac from threshold_search.py (geometric
mean over seeds where several), G = peak of rms(t)/rms(0) in the smallest-amplitude case.

    python prl_sm_threshold_Wi.py --data threshold_law_Wi.csv --out prl_sm_threshold_Wi.pdf
"""

import argparse

import numpy as np
import pandas as pd

import prl_style
from prl_style import plt
from matplotlib.ticker import FuncFormatter, NullFormatter

PLAIN = FuncFormatter(lambda v, _: f"{v:g}")

MARKERS = "osD^vp"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="threshold_law_Wi.csv")
    ap.add_argument("--width", default="double")
    ap.add_argument("--height", type=float, default=2.4)
    ap.add_argument("--out", default="prl_sm_threshold_Wi.pdf")
    args = ap.parse_args()

    prl_style.use()
    d = pd.read_csv(args.data).dropna(subset=["Ac", "G"])
    X = np.c_[np.ones(len(d)), np.log(d.G), np.log(d.Wi)]
    (lnc, mp, q), *_ = np.linalg.lstsq(X, np.log(d.Ac), rcond=None)
    p = -mp
    resid = np.log(d.Ac) - X @ np.array([lnc, mp, q])
    print(f"fit: A_c = {np.exp(lnc):.3g} Gamma^-{p:.2f} Wi^{q:.2f}; "
          f"rms scatter x{np.exp(resid.std()):.2f}, max x{np.exp(np.abs(resid).max()):.2f}, n = {len(d)}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(prl_style.width(args.width), args.height))
    for k, (z, g) in enumerate(d.groupby("Z")):
        g = g.sort_values("Wi")
        m = MARKERS[k % len(MARKERS)]
        a1.plot(g.Wi, g.Ac, m + "-", mfc="white", mec="black", color="black", lw=0.6, ms=4, label=f"$Z = {z:g}$")
        a2.plot(g.Wi, g.Ac * g.G ** p, m, mfc="white", mec="black", ms=4, label=f"$Z = {z:g}$")
    w = np.geomspace(d.Wi.min(), d.Wi.max(), 50)
    a2.plot(w, np.exp(lnc) * w ** q, color="0.5", lw=0.8, zorder=0,
            label=rf"${np.exp(lnc):.2g}\,\mathrm{{Wi}}^{{{q:.2f}}}$")
    for ax in (a1, a2):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\mathrm{Wi}$")
        ax.xaxis.set_major_formatter(PLAIN)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([1.5, 2, 3, 5, 10, 15])
    a1.set_ylabel(r"$A_c$")
    a2.set_ylabel(rf"$A_c\,\Gamma^{{{p:.2f}}}$")
    a1.legend(loc="lower right", ncol=2)
    a2.legend(loc="upper left")
    a1.text(0.03, 0.9, "(a)", transform=a1.transAxes)
    a2.text(0.9, 0.06, "(b)", transform=a2.transAxes)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    prl_style.save(fig, args.out)


if __name__ == "__main__":
    main()
