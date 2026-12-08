"""Where a sustained structured state exists at low Z: outcome map in the (Wi, Z) plane.

Each (Wi, Z) point is marked filled if every run there (all amplitudes and seeds) is still
structured at the end (rms_final > --rms-min), open if every run decayed, and grey if the
outcome differed between runs. Reads results.csv and
config.json of each sweep folder given (sweep_kr.py output; tau_R and eps_dot swept or fixed).

    python prl_sm_lowZ.py lowZ_survey lowZ_edge lowZ_lowWi --cont lowZ_fold_Wi2.0 ... --out prl_sm_lowZ.pdf

Folders after --cont are continuation runs (started from an established state with --init-from);
they are drawn as diamonds (filled: state kept; open: decayed) and do not enter the noise markers.

Only runs at --eps (default 1e-3, i.e. D = eps at Lbox = 1) are drawn as markers. With
--eps-lines E1 E2 ..., the lowest Z kept at each Wi is also drawn as a coloured line for each
other eps, from all folders given (noise and continuation) at that eps, e.g.

    python prl_sm_lowZ.py lowZ_survey ... --cont lowZ_fold_* lowZ_map_eps* lowZ_down_eps* \
        --eps-lines 5e-4 2e-3 4e-3
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

import prl_style
from prl_style import plt
from matplotlib.ticker import FuncFormatter, NullFormatter

PLAIN = FuncFormatter(lambda v, _: f"{v:g}")


def load(folder):
    r = pd.read_csv(os.path.join(folder, "results.csv"))
    fixed = json.load(open(os.path.join(folder, "config.json")))["fixed"]
    for k in ("tau_R", "eps_dot", "D", "Lbox"):
        if k not in r:
            r[k] = fixed.get(k, 1.0 if k == "Lbox" else np.nan)
    r["eps"] = r.D / r.Lbox**2
    return r[["tau_R", "eps_dot", "eps", "rms_final"]]


def sci(x):
    """5e-04 -> 5\times10^{-4} (mathtext)."""
    m, e = f"{x:.0e}".split("e")
    return (f"{m}\\times" if m != "1" else "") + f"10^{{{int(e)}}}"


def at_eps(r, eps):
    return r[np.isclose(r.eps, eps, rtol=1e-3)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--cont", nargs="*", default=[], help="continuation-run folders")
    ap.add_argument("--rms-min", type=float, default=0.1)
    ap.add_argument("--eps", type=float, default=1e-3, help="eps of the runs drawn as markers")
    ap.add_argument("--eps-lines", type=float, nargs="*", default=[],
                    help="other eps: draw their lowest-kept-Z line")
    ap.add_argument("--width", default="col")
    ap.add_argument("--height", type=float, default=2.8)
    ap.add_argument("--out", default="prl_sm_lowZ.pdf")
    args = ap.parse_args()

    prl_style.use()
    r_all = pd.concat([load(f) for f in args.folders])
    r = at_eps(r_all, args.eps)
    r["Z"] = (1 / (3 * r.tau_R)).round(1)
    r["Wi"] = r.eps_dot.round(3)
    r["ok"] = r.rms_final > args.rms_min
    g = r.groupby(["Wi", "Z"]).ok.agg(["mean", "size"]).reset_index()
    g["structured"] = g["mean"] > 0
    g["label"] = g.apply(lambda q: f"{int(round(q['mean'] * q['size']))}/{q['size']}", axis=1)
    print(g.pivot(index="Z", columns="Wi", values="label").fillna(".").to_string())

    fig, ax = plt.subplots(figsize=(prl_style.width(args.width), args.height))
    s, d, m = g[g["mean"] == 1], g[g["mean"] == 0], g[(g["mean"] > 0) & (g["mean"] < 1)]
    ax.plot(s.Wi, s.Z, "o", color="black", ms=4, label="structured")
    ax.plot(m.Wi, m.Z, "o", color="0.6", mec="black", ms=4, label="depends on run")
    ax.plot(d.Wi, d.Z, "o", mfc="white", mec="black", ms=4, label="decays")
    if args.cont:
        c_all = pd.concat([load(f) for f in args.cont])
        c = at_eps(c_all, args.eps)
        c["Z"] = (1 / (3 * c.tau_R)).round(1)
        c["Wi"] = c.eps_dot.round(3)
        c["ok"] = c.rms_final > args.rms_min
        ck, cd = c[c.ok], c[~c.ok]
        ax.plot(ck.Wi * 1.03, ck.Z, "D", color="black", ms=3.5, label="continued: kept")
        ax.plot(cd.Wi * 1.03, cd.Z, "D", mfc="white", mec="black", ms=3.5, label="continued: decays")
        kept = pd.concat([g[g.structured][["Wi", "Z"]], ck[["Wi", "Z"]]])
    else:
        kept = g[g.structured][["Wi", "Z"]]
    # lowest Z where any run (noise or continued) stays structured, joined
    low = kept.groupby("Wi").Z.min()
    ax.plot(low.index, low.values, color="0.5", lw=0.8, zorder=0,
            label=rf"$\epsilon = {sci(args.eps)}$" if args.eps_lines else None)
    if args.eps_lines:
        from viz_common import SERIES

        every = pd.concat([r_all] + ([c_all] if args.cont else []))
        every["Z"] = (1 / (3 * every.tau_R)).round(1)
        every["Wi"] = every.eps_dot.round(3)
        every = every[every.rms_final > args.rms_min]
        for col, e in zip(SERIES, args.eps_lines):
            low_e = at_eps(every, e).groupby("Wi").Z.min()
            if low_e.empty:
                print(f"no structured runs at eps = {e:g}")
                continue
            print(f"eps = {e:g}: lowest Z kept", dict(low_e))
            ax.plot(low_e.index, low_e.values, "-s", color=col, lw=0.8, ms=2.5, zorder=1,
                    label=rf"$\epsilon = {sci(e)}$")
    ax.set_xscale("log")
    ax.set_xticks([1, 1.5, 2, 3, 5, 7, 10])
    ax.xaxis.set_major_formatter(PLAIN)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"$\mathrm{Wi}$")
    ax.set_ylabel(r"$Z$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.5)
    fig.tight_layout(pad=0.3)
    prl_style.save(fig, args.out)


if __name__ == "__main__":
    main()
