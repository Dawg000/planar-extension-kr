"""PRL supplemental figure: the saturated state against epsilon = D / L_box^2 (Wi = 10, Z = 50).

  python prl_sm_eps.py [--points lc_points.csv] [--sweeps z50_jdp_params_D_sweep]
      [--stress stress_sat.csv stress_box4.csv stress_low_eps.csv] [--add RUN [RUN ...]]
      [--plateau 1e-3] [--min-resolution 1.25] [--out prl_sm_eps.pdf]

(a) l_c / l_D, the cutoff length across the stripes (structure_kr's cutoff_across, stretch
    field, window 0.5:1) over the diffusion length l_D = sqrt(D / eps_dot).
(b) the saturated tensile stress N1 = <tau_xx - tau_yy> over its homogeneous value
    (stress_kr.py; error bars are the sd over frames).

Box size and D enter only through epsilon = D / L_box^2 (VALIDATION_LOG 3.9), so runs at
different L_box are plotted against epsilon, with a marker per L_box. Both ratios are
unchanged by the rescaling (l_c and l_D scale the same way).

Sources of the points:
  --points  CSV of single runs (run, D, Lbox, N, cutoff_across, sqrt_D_over_rate, note), in
            code units. --add RUN:CASE computes a run with structure_kr and appends it.
  --sweeps  sweep folders with a structure_kr sweep CSV (SWEEP/structure_stretch.csv);
            L_box and N per case come from the sweep's config.
  --stress  stress_kr.py CSVs; rows are kept at Wi_d = 10, Wi_R = 0.0667, one per case.
Runs with fewer than --min-resolution grid points per l_D are left out. The dotted line in
each panel is the mean over the points with epsilon <= --plateau, printed with its spread.
"""

import argparse
import csv
import math
import os

import matplotlib.pyplot as plt
import numpy as np

import prl_style
from viz_common import INK
from viz_sweep import case_params, load_sweep

MARKERS = {0.5: "<", 1.0: "o", 2.0: "s", 4.0: "D"}
WI_D, WI_R = 10.0, 0.0667
POINT_FIELDS = ["run", "D", "Lbox", "N", "cutoff_across", "sqrt_D_over_rate", "note"]


def resolution(D, eps_dot, N, Lbox):
    return math.sqrt(D / eps_dot) * N / Lbox


def add_points(runs, path):
    import structure_kr as S
    from fourier_kr import parse_window

    new = []
    for spec in runs:
        folder, _, case = spec.rpartition(":")
        config, rows, _ = load_sweep(folder)
        row = rows[int(case)]
        p = case_params(config, row)
        r = S.analyse(folder, config, row, "stretch", parse_window("0.5:1"), with_pattern=False)
        new.append(dict(run=f"{os.path.basename(os.path.normpath(folder))}:{case}", D=p.D,
                        Lbox=f"{r['L']:g}", N=p.N, cutoff_across=r["cutoff_across"],
                        sqrt_D_over_rate=r["sqrt_D_over_rate"], note="prl_sm_eps.py --add"))
        print(f"added {new[-1]['run']}: l_c / l_D = {r['cutoff_across'] / r['sqrt_D_over_rate']:.3f}")
    exists = os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=POINT_FIELDS)
        if not exists:
            w.writeheader()
        w.writerows(new)


def lc_points(points_path, sweeps, min_res):
    out = []  # (eps, Lbox, ratio, label)
    if os.path.exists(points_path):
        for r in csv.DictReader(open(points_path)):
            D, L, N = float(r["D"]), float(r["Lbox"]), int(float(r["N"]))
            eps_dot = D / float(r["sqrt_D_over_rate"]) ** 2
            if resolution(D, eps_dot, N, L) < min_res:
                continue
            out.append((D / L**2, L, float(r["cutoff_across"]) / float(r["sqrt_D_over_rate"]), r["run"]))
    for folder in sweeps:
        config, rows, _ = load_sweep(folder)
        for r in csv.DictReader(open(os.path.join(folder, "structure_stretch.csv"))):
            p = case_params(config, rows[int(r["case"])])
            if resolution(p.D, p.eps_dot, p.N, p.Lbox) < min_res:
                continue
            out.append((p.D / p.Lbox**2, float(p.Lbox),
                        float(r["cutoff_across"]) / float(r["sqrt_D_over_rate"]), f"{folder}:{r['case']}"))
    return out


def stress_points(paths):
    seen = {}
    for path in paths:
        for r in csv.DictReader(open(path)):
            if abs(float(r["Wi_d"]) - WI_D) > 0.01 * WI_D or abs(float(r["Wi_R"]) - WI_R) > 0.01 * WI_R:
                continue
            L = float(r["Lbox"])
            seen[r["case"]] = (float(r["D"]) / L**2, L, float(r["ratio"]), float(r["ratio_sd"]))
    return list(seen.values())


def plateau(eps, y, cut):
    sel = np.asarray(eps) <= cut
    return (float(np.mean(np.asarray(y)[sel])), float(np.min(np.asarray(y)[sel])),
            float(np.max(np.asarray(y)[sel])), int(sel.sum())) if sel.any() else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", default="lc_points.csv")
    ap.add_argument("--sweeps", nargs="*", default=["z50_jdp_params_D_sweep"])
    ap.add_argument("--stress", nargs="*", default=["stress_sat.csv", "stress_box4.csv", "stress_low_eps.csv"])
    ap.add_argument("--add", nargs="+", metavar="RUN", help="SWEEP_DIR:CASE to analyse and append to --points")
    ap.add_argument("--plateau", type=float, default=1e-3)
    ap.add_argument("--min-resolution", type=float, default=1.25)
    ap.add_argument("--width", default="col")
    ap.add_argument("--height", type=float, default=3.4)
    ap.add_argument("--out", default="prl_sm_eps.pdf")
    args = ap.parse_args(argv)
    if args.add:
        add_points(args.add, args.points)

    lc = lc_points(args.points, args.sweeps, args.min_resolution)
    st = stress_points(args.stress)
    prl_style.use()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(prl_style.width(args.width), args.height), sharex=True)
    style = dict(ls="none", ms=3.6, mfc="white", mec=INK, mew=0.7, color=INK)
    for eps, L, y, _ in lc:
        ax1.plot(eps, y, marker=MARKERS.get(L, "x"), **style)
    for eps, L, y, sd in st:
        ax2.errorbar(eps, y, yerr=sd, marker=MARKERS.get(L, "x"), elinewidth=0.5, capsize=1.2, **style)

    for ax, pts, name in ((ax1, [(e, y) for e, _, y, *_ in lc], "l_c / l_D"),
                          (ax2, [(e, y) for e, _, y, _ in st], "N1_sat / N1_hom")):
        pl = plateau(*zip(*pts), args.plateau) if pts else None
        if pl:
            ax.axhline(pl[0], color=INK, lw=0.5, ls=(0, (1, 1.5)), zorder=0)
            print(f"{name}: mean {pl[0]:.3f} (range {pl[1]:.3f}-{pl[2]:.3f}) over {pl[3]} points with eps <= {args.plateau:g}")
    ax1.set_ylabel(r"$\ell_c/\ell_D$")
    ax2.set_ylabel(r"$N_1^\mathrm{sat}/N_1^\mathrm{hom}$")
    ax2.set_xscale("log")
    ax2.set_xlabel(r"$\epsilon = D/L_\mathrm{box}^2$")
    boxes = sorted({L for _, L, *_ in lc} | {L for _, L, *_ in st})
    proxies = [plt.Line2D([], [], marker=MARKERS.get(L, "x"), **style) for L in boxes]
    ax1.legend(proxies, [rf"$L_\mathrm{{box}} = {L:g}$" for L in boxes], loc="lower left",
               handletextpad=0.2, ncol=2, columnspacing=0.8)
    ax1.margins(y=0.08)
    ax1.text(0.97, 0.93, "(a)", transform=ax1.transAxes, ha="right", va="top")
    ax2.text(0.03, 0.93, "(b)", transform=ax2.transAxes, ha="left", va="top")
    fig.tight_layout(pad=0.3, h_pad=0.3)
    prl_style.save(fig, args.out)


if __name__ == "__main__":
    main()
