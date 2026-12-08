"""Saturated-state statistics against Wi (fixed Z) and against Z (fixed Wi).

Rows: cutoff length lc (scaled by the Rouse diffusion length (D tau_R)^1/2, or by eps^1/2 with
--lc-norm eps), tensile-stress ratio N1_sat / N1_homog, stripe tilt.
Left column: against Wi at fixed Z (--z-fixed). Right column: against Z, one series per Wi
listed in --wi-fixed.
Open markers: lc below 1.25 grid spacings (lc_over_dx < 1.25), i.e. not resolved.

Data: satstats.csv (columns run, Z, Wi, N, D, lc, N1_ratio, tilt, lc_over_dx), one row per
saturated run; lc from `structure_kr.py case --field stretch` (cutoff across), N1 ratio from
stress_kr.py, tilt = median over |k| l_D < 0.6 from tilt_kr.py.

    python prl_sm_satstats.py --data satstats.csv --out prl_sm_satstats.pdf
"""

import argparse

import numpy as np
import pandas as pd

import prl_style
from prl_style import plt
from matplotlib.ticker import FuncFormatter, NullFormatter

PLAIN = FuncFormatter(lambda v, _: f"{v:g}")

INK = "black"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="satstats.csv")
    ap.add_argument("--z-fixed", type=float, nargs="+", default=[50.0, 100.0])
    ap.add_argument("--wi-fixed", type=float, nargs="+", default=[4.64, 10.0])
    ap.add_argument("--lc-norm", choices=("rouse", "eps"), default="rouse")
    ap.add_argument("--min-resolution", type=float, default=1.25)
    ap.add_argument("--width", default="double")
    ap.add_argument("--height", type=float, default=4.6)
    ap.add_argument("--out", default="prl_sm_satstats.pdf")
    args = ap.parse_args()

    prl_style.use()
    d = pd.read_csv(args.data)
    if args.lc_norm == "rouse":  # tau_d = 1, tau_R = 1/(3Z)
        d["lc_scaled"] = d.lc / np.sqrt(d.D / (3 * d.Z))
        lc_label = r"$\ell_c/(D\tau_R)^{1/2}$"
    else:
        d["lc_scaled"] = d.lc / np.sqrt(d.D)
        lc_label = r"$\ell_c/\epsilon^{1/2}$"
    left = [(d[np.isclose(d.Z, z)], z) for z in args.z_fixed]
    right = [(d[np.isclose(d.Wi, w)], w) for w in args.wi_fixed]
    cols = [("Wi", left, r"$\mathrm{Wi}$"), ("Z", right, r"$Z$")]
    rows = [("lc_scaled", lc_label),
            ("N1_ratio", r"$N_1^{\mathrm{sat}}/N_1^{\mathrm{hom}}$"),
            ("tilt", r"tilt (deg)")]

    fig, axes = plt.subplots(3, 2, figsize=(prl_style.width(args.width), args.height), sharex="col", sharey="row")
    for j, (x, series, xlabel) in enumerate(cols):
        xs = sorted(set().union(*[set(sub[x]) for sub, _ in series]))
        for i, (y, ylabel) in enumerate(rows):
            ax = axes[i, j]
            for k, (sub, w) in enumerate(series):
                sub = sub.sort_values(x)
                ok = sub.lc_over_dx >= args.min_resolution
                m = "os^D"[k % 4]
                lab = (rf"$Z = {w:g}$" if j == 0 else rf"$\mathrm{{Wi}} = {w:g}$") if w is not None else None
                ax.plot(sub[x], sub[y], color=INK, lw=0.6, zorder=1)
                ax.plot(sub[x][ok], sub[y][ok], m, mfc="white", mec=INK, ms=4, zorder=2,
                        label=lab if i == 1 else None)
                ax.plot(sub[x][~ok], sub[y][~ok], m, mfc="none", mec="0.55", ms=4, ls="none", zorder=2)
            if i == 1 and len(series) > 1:
                ax.legend(loc="lower left")
            ax.set_xscale("log")
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 2:
                ax.set_xlabel(xlabel)
            ax.set_title(f"({'abcdef'[2 * i + j]})", loc="left", pad=2)
            ax.xaxis.set_major_formatter(PLAIN)
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xticks(xs)
    if (d.lc_over_dx < args.min_resolution).any():
        axes[0, 1].text(1.0, 1.02, rf"grey: $\ell_c < {args.min_resolution:g}\,\Delta x$",
                        transform=axes[0, 1].transAxes, ha="right", va="bottom", color="0.4", fontsize=6.5)
    fig.tight_layout(pad=0.3, h_pad=0.2, w_pad=1.0)
    prl_style.save(fig, args.out)


if __name__ == "__main__":
    main()
