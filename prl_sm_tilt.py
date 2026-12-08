"""PRL supplemental figure: stripe tilt against scale, from tilt_kr.py output.

  python prl_sm_tilt.py [tilt_stretch.json] [--runs KEY ...] [--split 0.6]
      [--dist-run KEY] [--smooth 1.5] [--out prl_sm_tilt.pdf]

(a) Power-weighted distribution of the stripe tilt phi (angle of the stripes from the
    extension axis; wavevector angle minus 90 degrees, folded by the mirror symmetry) for the
    run --dist-run (default: the one with the smallest epsilon): |k| l_D < --split (solid) and
    >= --split (dashed), each smoothed with a Gaussian of --smooth degrees (the same kernel
    tilt_kr.py uses to find the peak; the 1-degree histogram is spiky at small |k|, where
    the cell holds few modes) and scaled to a maximum of 1. The dotted line is pi/12. The
    low-|k| median is printed too.
(b) Peak tilt in each |k| l_D band for every run in the JSON (or --runs), one marker per run,
    plotted at the band's geometric centre (the lowest band at half its upper edge), with
    runs staggered by a few per cent in |k| so equal values stay visible. The variance
    fraction in each band, averaged over the runs, is printed.
"""

import argparse
import json
import math

import matplotlib.pyplot as plt
import numpy as np

import prl_style
from viz_common import INK

MARKERS = ["o", "s", "D", "^", "v", "<", ">"]


def band_centre(lo, hi):
    return 0.5 * hi if lo == 0 else math.sqrt(lo * hi)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json", nargs="?", default="tilt_stretch.json")
    ap.add_argument("--runs", nargs="+", help="keys of the JSON to plot in (b) (default all)")
    ap.add_argument("--dist-run", help="key for panel (a) (default: smallest epsilon)")
    ap.add_argument("--split", type=float, default=0.6, help="|k| l_D dividing the two curves in (a)")
    ap.add_argument("--smooth", type=float, default=1.5, help="Gaussian smoothing of (a), degrees")
    ap.add_argument("--width", default="col")
    ap.add_argument("--height", type=float, default=1.9)
    ap.add_argument("--out", default="prl_sm_tilt.pdf")
    args = ap.parse_args(argv)
    data = json.load(open(args.json))
    keys = args.runs or sorted(data, key=lambda k: data[k]["eps"])
    dist_key = args.dist_run or min(keys, key=lambda k: data[k]["eps"])

    prl_style.use()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(prl_style.width(args.width), args.height))

    r = data[dist_key]
    phi = np.array(r["centres"])
    bands = [b for b in r["bands"] if math.isfinite(b["hi"])]
    low = sum(np.array(b["hist"]) for b in bands if b["hi"] <= args.split)
    high = sum(np.array(b["hist"]) for b in bands if b["lo"] >= args.split)
    median = float(np.interp(0.5, np.cumsum(low) / low.sum(), phi))  # before smoothing (edge loss at 0)
    low, high = smooth(low, args.smooth), smooth(high, args.smooth)
    ax1.plot(phi, low / low.max(), color=INK, lw=0.9, label=rf"$|\mathbf{{k}}|\ell_D < {args.split:g}$")
    ax1.plot(phi, high / high.max(), color=INK, lw=0.9, ls=(0, (4, 1.5)), label=rf"$|\mathbf{{k}}|\ell_D \geq {args.split:g}$")
    ax1.axvline(15.0, color=INK, lw=0.5, ls=(0, (1, 1.5)))
    ax1.set_xlim(0, 60)
    ax1.set_ylim(0, 1.08)
    ax1.set_xlabel(r"tilt $\varphi$ (deg)")
    ax1.set_ylabel("power (scaled)")
    ax1.legend(loc="center right", handlelength=2.2)
    print(f"(a) {dist_key}: eps = {r['eps']:.3g}; variance fraction below / above the split: "
          f"{low.sum():.2f} / {high.sum():.2f}; low-|k| peak {phi[np.argmax(low)]:.1f}, median {median:.1f}")

    fracs = {}
    for i, k in enumerate(keys):
        bs = [b for b in data[k]["bands"] if math.isfinite(b["hi"])]
        stagger = 1.0 + 0.06 * (i - (len(keys) - 1) / 2)
        x = [band_centre(b["lo"], b["hi"]) * stagger for b in bs]
        y = [b["peak"] for b in bs]
        ax2.plot(x, y, ls="none", marker=MARKERS[i % len(MARKERS)], ms=3.6, mfc="white", mec=INK, mew=0.7,
                 label=rf"$\epsilon = {fmt_eps(data[k]['eps'])}$")
        for b in bs:
            fracs.setdefault((b["lo"], b["hi"]), []).append(b["frac"])
    ax2.axhline(15.0, color=INK, lw=0.5, ls=(0, (1, 1.5)))
    ax2.set_xscale("log")
    ax2.set_ylim(0, 20)
    ax2.set_xlabel(r"$|\mathbf{k}|\ell_D$")
    ax2.set_ylabel(r"peak tilt (deg)")
    ax2.legend(loc="lower left", handletextpad=0.2)
    ax1.text(0.96, 0.96, "(a)", transform=ax1.transAxes, ha="right", va="top")
    ax2.text(0.04, 0.96, "(b)", transform=ax2.transAxes, ha="left", va="top")
    for (lo, hi), f in fracs.items():
        print(f"(b) |k| l_D {lo:g}-{hi:g}: variance fraction {np.mean(f):.2f} (mean of {len(f)} runs)")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    prl_style.save(fig, args.out)


def smooth(h, sig):
    if sig <= 0:
        return np.asarray(h, float)
    k = np.arange(-4 * sig, 4 * sig + 1.0, 1.0)
    g = np.exp(-0.5 * (k / sig) ** 2)
    return np.convolve(h, g / g.sum(), "same")


def fmt_eps(e):
    """1e-3 -> 10^{-3}; 4.69e-4 -> 4.7\\times10^{-4} (mathtext)."""
    ex = int(math.floor(math.log10(e)))
    m = float(f"{e / 10**ex:.2g}")
    return rf"10^{{{ex}}}" if m == 1 else rf"{m:g}\times10^{{{ex}}}"

if __name__ == "__main__":
    main()
