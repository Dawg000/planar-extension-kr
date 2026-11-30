"""Does the instability change the measured extensional stress? Cell-averaged stress of saved
runs against the homogeneous steady state (needs --save-fields, which stores the cell mean).

  python stress_kr.py SWEEP_DIR:CASE [SWEEP_DIR:CASE ...] [--skip-strain 2] [--out stress.png]

What a rheometer would see is the cell-averaged stress. For each frame:

  N1_p   polymer tensile stress difference <tau_xx - tau_yy> / G = <S_xx> - <S_yy>
  ratio  N1_p / N1_p(homogeneous steady state at the same parameters)
  eta_E  apparent extensional viscosity (sigma_xx - sigma_yy) / eps_dot, polymer + solvent;
         the solvent adds 4 eta_s exactly, since the perturbation velocity averages to zero
         over the cell (and is negligible at eta_s = 1e-3)
  <S_xy> the mean shear stress (should stay ~0 by symmetry)

averaged over the saturated window (from where rms(C - <C>) first reaches half its median
over the last third of the run, plus --skip-strain, to the end), with the standard deviation
over frames. Writes OUT (left: the ratio against strain for the cases picked by --traces,
default the first three; right: the window mean ± sd of the ratio for every case) and OUT.csv.
"""

import argparse
import csv
import os

import numpy as np

from fields_kr import load_frames
from kr_solver import XX, XY, YY, stress_conformation
from sweep_kr import steady_state
from viz_sweep import case_params, load_sweep


def saturated(strain, rms, skip):
    ref = np.median(rms[strain >= strain[-1] - (strain[-1] - strain[0]) / 3])
    k = int(np.argmax(rms >= 0.5 * ref))
    return np.where(strain >= strain[k] + skip)[0], ref


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cases", nargs="+", metavar="SWEEP_DIR:CASE")
    ap.add_argument("--skip-strain", type=float, default=2.0)
    ap.add_argument("--out", default="stress.png")
    ap.add_argument("--traces", type=int, nargs="+", default=[0, 1, 2],
                    help="indices (into the case list) of the runs drawn against strain")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from viz_common import INK, INK2, MUTED, SERIES, SURFACE
    from viz_sweep import style_plot

    n = len(args.cases)
    fig, (ax, a2) = plt.subplots(1, 2, figsize=(13, max(4.4, 0.3 * n + 1.6)), dpi=150,
                                 gridspec_kw=dict(width_ratios=(1.4, 1)))
    fig.patch.set_facecolor(SURFACE)
    style_plot(ax)
    style_plot(a2)
    rows = []
    print(f"{'case':32s} {'Wi_d':>5s} {'Wi_R':>7s} {'D':>7s} {'Lbox':>4s} {'rms sat':>7s} "
          f"{'N1 homog':>9s} {'N1 sat':>9s} {'ratio':>6s} {'± sd':>6s} {'eta_E homog':>11s} {'eta_E sat':>9s} {'<Sxy>':>8s}")
    for i, spec in enumerate(args.cases):
        folder, _, c = spec.rpartition(":")
        c = int(c)
        config, rws, _ = load_sweep(folder)
        p = case_params(config, rws[c])
        fr = load_frames(folder, c)
        if "mean" not in fr:
            raise SystemExit(f"{spec}: no cell mean stored (older sweep)")
        S0 = stress_conformation(steady_state(p), p)
        n1_0 = S0[XX] - S0[YY]
        m = fr["mean"]
        n1 = m[:, XX] - m[:, YY]
        s = fr["strain"]
        d = fr["dC"][:, :3].astype(float)
        rms = np.sqrt(((d - d.mean(axis=(2, 3), keepdims=True)) ** 2).mean(axis=(1, 2, 3)))
        sel, rsat = saturated(s, rms, args.skip_strain)
        ratio = n1 / n1_0
        eta0 = (p.G * n1_0 + 4 * p.eta_s * p.eps_dot) / p.eps_dot
        eta_s = (p.G * n1[sel].mean() + 4 * p.eta_s * p.eps_dot) / p.eps_dot
        name = f"{os.path.basename(folder.rstrip('/'))}:{c}"
        wd, wr = p.eps_dot * p.lam, p.eps_dot * p.tau_R
        print(f"{name:32s} {wd:5.3g} {wr:7.3g} {p.D:7.2g} {p.Lbox:4g} {rsat:7.3f} {n1_0:9.4f} "
              f"{n1[sel].mean():9.4f} {ratio[sel].mean():6.3f} {ratio[sel].std():6.3f} {eta0:11.4f} "
              f"{eta_s:9.4f} {m[sel, XY].mean():+8.4f}")
        rows.append(dict(case=name, Wi_d=wd, Wi_R=wr, D=p.D, Lbox=p.Lbox, N=p.N, rms_sat=rsat,
                         N1_homog=n1_0, N1_sat=n1[sel].mean(), ratio=ratio[sel].mean(),
                         ratio_sd=ratio[sel].std(), eta_E_homog=eta0, eta_E_sat=eta_s,
                         Sxy_mean=m[sel, XY].mean(), window_start=s[sel[0]], window_end=s[sel[-1]]))
        if i in args.traces:
            k = args.traces.index(i)
            ax.plot(s, ratio, color=SERIES[k % len(SERIES)], lw=1.2, label=f"{name} (Wi_d {wd:.3g}, Wi_R {wr:.3g})")
    ax.axhline(1, color=MUTED, ls=":", lw=1)
    ax.set_xlabel("Hencky strain ε", color=INK2, fontsize=9)
    ax.set_ylabel("⟨τ_xx − τ_yy⟩ / homogeneous value", color=INK2, fontsize=9)
    ax.set_title("Cell-averaged tensile stress / homogeneous value", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)
    y = np.arange(n)[::-1]
    r = np.array([x["ratio"] for x in rows])
    sd = np.array([x["ratio_sd"] for x in rows])
    a2.errorbar(r, y, xerr=sd, fmt="o", color=SERIES[0], ms=5, capsize=2, lw=1)
    a2.axvline(1, color=MUTED, ls=":", lw=1)
    a2.set_yticks(y)
    a2.set_yticklabels([f"{x['case']}  (Wi_d {x['Wi_d']:.3g}, Wi_R {x['Wi_R']:.3g}, D {x['D']:g}, L {x['Lbox']:g})"
                        for x in rows], fontsize=7, color=INK2)
    a2.set_xlabel("saturated mean / homogeneous (± sd over frames)", color=INK2, fontsize=9)
    a2.set_title("Steady tensile-stress ratio", color=INK, fontsize=10, loc="left")
    fig.text(0.01, 0.005, "Polymer stress only; the solvent adds 4 η_s ε̇ in both states.", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(args.out, facecolor=SURFACE)
    with open(os.path.splitext(args.out)[0] + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out} and {os.path.splitext(args.out)[0]}.csv")


if __name__ == "__main__":
    main()
