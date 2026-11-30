"""State-space portrait of the subcritical instability: where trajectories go relative to the
edge state (needs saved fields; rolie_poly, L_max = 0, non-log, like budget_kr.py).

  python phase_kr.py edge_464:0:edge viz_B_straddle_464:0:"0.7 amp_c" \\
      viz_B_straddle_464:1:"1.4 amp_c" viz_A_transient:1:linear --out phase_464.png

Each spec is FOLDER:CASE[:LABEL]. For every saved frame the fluctuation c = C - <C> is split
into the terms of budget_kr.py. Two panels:

  (a) net growth rate d ln rms / d strain against rms, averaged over one KR period (the
      remap wobble removed). This is the one-dimensional picture of a subcritical
      instability: the rate is negative between the homogeneous state (rms -> 0) and the
      edge state, zero on the edge state, positive between the edge and the saturated state,
      and zero again on the saturated state. Trajectories cross zero where they stall.
      The rate is not a function of rms alone: the first few units of strain (the non-modal
      transient) depend on the shape of the fluctuation, so curves cross there. The picture
      applies once a trajectory has lost its initial shape.
  (b) rms against strain for the same trajectories, for reference.

The csv also has production (base + feedback + nl_stretch) and loss (-(reptation +
retraction + diffusion + advection)), both as d(rms^2/2)/d strain, for other projections.

Prints, per trajectory, the rms range and the rms values where the period-averaged rate
changes sign (candidate fixed points: the edge and saturated states). Writes OUT and OUT.csv
(one row per frame).
"""

import argparse
import csv
import os

import numpy as np

from budget_kr import TERMS, frame_budget
from fields_kr import load_frames
from kr_solver import KRSolver
from viz_sweep import case_params, load_sweep

GAIN = ("base", "feedback", "nl_stretch")
LOSS = ("reptation", "retraction", "diffusion", "advection")


def trajectory(folder, case):
    config, rows, _ = load_sweep(folder)
    p = case_params(config, rows[case])
    if p.L_max or p.log_conformation or p.model != "rolie_poly":
        raise SystemExit(f"{folder}:{case}: only rolie_poly with L_max = 0 and log_conformation = false")
    fr = load_frames(folder, case)
    res = [frame_budget(fr, p, f) for f in range(len(fr["strain"]))]
    E = np.array([r[0] for r in res])
    rates = {k: np.array([r[1][k] for r in res]) for k in TERMS}
    s = fr["strain"]
    per = float(np.median(np.diff(s))) if len(s) > 1 else 1.0
    eps_p = KRSolver(p, 10).lat.eps_p
    w = max(1, int(round(eps_p / per)))  # frames per KR period
    net = sum(rates.values())
    smooth = np.convolve(net, np.ones(w) / w, mode="same")
    h = w // 2
    smooth[:h] = np.nan  # the moving average is incomplete there
    smooth[len(s) - h:] = np.nan
    gain = E * 2 * sum(rates[k] for k in GAIN)  # d(rms^2/2)/d strain = 2E * rate
    loss = -E * 2 * sum(rates[k] for k in LOSS)
    return dict(p=p, strain=s, rms=np.sqrt(2 * E), net=net, smooth=smooth, gain=gain, loss=loss,
                feedback=2 * E * rates["feedback"], retraction=-2 * E * rates["retraction"])


def zero_crossings(rms, rate):
    ok = np.isfinite(rate)
    r, x = rms[ok], rate[ok]
    out = []
    for i in range(len(x) - 1):
        if x[i] == 0 or x[i] * x[i + 1] < 0:
            f = x[i] / (x[i] - x[i + 1]) if x[i] != x[i + 1] else 0.0
            out.append((r[i] * (r[i + 1] / r[i]) ** f, "down" if x[i] > 0 else "up"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("specs", nargs="+", metavar="FOLDER:CASE[:LABEL]")
    ap.add_argument("--out", default="phase.png")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from viz_common import GRID, INK, INK2, MUTED, SERIES, SURFACE
    from viz_sweep import style_plot

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    for a in (a0, a1):
        style_plot(a)
    table = []
    for i, spec in enumerate(args.specs):
        parts = spec.split(":", 2)
        folder, case = parts[0], int(parts[1])
        label = parts[2] if len(parts) > 2 else f"{os.path.basename(folder.rstrip('/'))}:{case}"
        tr = trajectory(folder, case)
        col = SERIES[i % len(SERIES)]
        a0.plot(tr["rms"], tr["smooth"], color=col, lw=1.6, label=label)
        ok = np.isfinite(tr["smooth"])
        if ok.any():
            k = np.argmax(ok)
            a0.plot(tr["rms"][k], tr["smooth"][k], "o", color=col, ms=4)  # start
        a1.plot(tr["strain"], tr["rms"], color=col, lw=1.4, label=label)
        zc = zero_crossings(tr["rms"], tr["smooth"])
        p = tr["p"]
        print(f"{label}: Wi_d {p.eps_dot * p.lam:.3g}, Wi_R {p.eps_dot * p.tau_R:.3g}; strain "
              f"{tr['strain'][0]:.1f}-{tr['strain'][-1]:.1f}; rms {tr['rms'].min():.3g}-{tr['rms'].max():.3g}; "
              f"period-averaged rate changes sign at rms "
              + (", ".join(f"{r:.3g} ({d})" for r, d in zc[:8]) if zc else "never")
              + (f" ... ({len(zc)} in all)" if len(zc) > 8 else ""))
        for j in range(len(tr["strain"])):
            table.append(dict(label=label, strain=tr["strain"][j], rms=tr["rms"][j], rate=tr["net"][j],
                              rate_period_avg=tr["smooth"][j], production=tr["gain"][j], loss=tr["loss"][j],
                              feedback=tr["feedback"][j], retraction_loss=tr["retraction"][j]))

    a0.axhline(0, color=INK2, lw=0.9)
    yl = np.nanpercentile(np.abs([r["rate_period_avg"] for r in table]), 99)
    a0.set_ylim(-1.1 * yl, 1.1 * yl)
    a0.set_xscale("log")
    a0.set_xlabel("rms(C − ⟨C⟩)", color=INK2, fontsize=9)
    a0.set_ylabel("d ln rms / dε, averaged over one KR period", color=INK2, fontsize=8)
    a0.set_title("(a) net growth rate against size (dot: start)", loc="left", color=INK, fontsize=9)
    a1.set_yscale("log")
    a1.set_xlabel("Hencky strain ε", color=INK2, fontsize=9)
    a1.set_ylabel("rms(C − ⟨C⟩)", color=INK2, fontsize=9)
    a1.set_title("(b) size against strain", loc="left", color=INK, fontsize=9)
    a0.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=min(4, len(args.specs)))
    if args.title:
        fig.suptitle(args.title, color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(args.out, facecolor=SURFACE)
    path = os.path.splitext(args.out)[0] + ".csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"wrote {args.out} and {path}")


if __name__ == "__main__":
    main()
