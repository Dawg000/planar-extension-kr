"""Lifetimes of the structured state: how long a saturated state survives after a parameter
change before it collapses to the homogeneous flow, over many realisations.

  # 1. realisations: start every case from the same saturated state, with weak forcing
  #    (forcing_seed differs) so the trajectories decorrelate; several tau_R at once
  python sweep_kr.py --model rolie_poly --set log_conformation=false --set N=128 \\
      --set D=0.001 --set eta_s=0.001 --set beta=0.045 --set L_max=0 --set eps_dot=10 \\
      --sweep tau_R=0.012,0.015,0.018 --sweep forcing_seed=1:20:20 --set forcing_amp=1e-4 \\
      --init-from z50_jdp_params_s0:0 --amp 0 --strain 100 --saturation 100 \\
      --steps-per-period 1000 --max-cfl 1.5 --decay-stop 0.01 --workers 8 --out life_Z50
  # 2. survival statistics per tau_R
  python lifetime_kr.py life_Z50 --out life_Z50.png
  # 3. Weibull shape (memoryless or not) for one value, with the escape tool
  python escape_kr.py life_Z50.csv --folder life_Z50:tau_R=0.015 --out life_015.png

A run counts as decayed at the first strain where rms(C - <C>) falls below --level times
its initial rms; runs that never do are right-censored at their last strain. For each value
of the swept parameter other than forcing_seed this prints the number decayed, the
Kaplan-Meier median lifetime, and a dead time t0 (first decay) plus constant decay rate
r = (number decayed) / sum(t - t0), whose inverse is the mean lifetime after t0 if decay is
memoryless (exponential survival, as for transient chaos: pipe-flow puffs). Writes OUT
(survival curves) and OUT.csv in the force_kr.py format (tipped = decayed), which
escape_kr.py reads.
"""

import argparse
import os

import numpy as np
import pandas as pd

from viz_sweep import load_sweep


def lifetimes(folder, level):
    config, rows, series = load_sweep(folder)
    swept = [k for k in config.get("sweeps", {}) if k != "forcing_seed"]
    out = []
    for c, row in rows.items():
        z = np.load(os.path.join(folder, "series", f"case_{c:04d}.npz"))
        eps = float(row["eps_dot"])
        t, rms = z["t"] * eps, z["rms"]
        below = np.nonzero(rms < level * rms[0])[0]
        key = ",".join(f"{k}={float(row[k]):g}" for k in swept)
        out.append(dict(folder=f"{folder.rstrip('/')}:{key}" if key else folder.rstrip("/"),
                        forcing_amp=float(row.get("forcing_amp", 0.0) or 0.0),
                        forcing_seed=row.get("forcing_seed", ""), status=row["status"],
                        tipped=bool(len(below)), tip_strain=float(t[below[0]]) if len(below) else np.nan,
                        strain_end=float(t[-1]), **{k: float(row[k]) for k in swept}))
    return pd.DataFrame(out)


def survival(t, event):
    """Kaplan-Meier steps [(t, S)] and the median (nan if S stays above 1/2)."""
    order = np.argsort(t)
    at_risk, S, km = len(t), 1.0, [(0.0, 1.0)]
    for ti, ei in zip(t[order], event[order]):
        if ei:
            S *= 1 - 1 / at_risk
            km.append((ti, S))
        at_risk -= 1
    km = np.array(km)
    below = km[km[:, 1] <= 0.5]
    return km, (below[0, 0] if len(below) else np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--level", type=float, default=0.1, help="decayed: rms below this x its initial value")
    ap.add_argument("--out", default="lifetime.png")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from viz_common import INK, INK2, SERIES, SURFACE
    from viz_sweep import style_plot

    d = pd.concat([lifetimes(f, args.level) for f in args.folders], ignore_index=True)
    bad = d.status.astype(str).str.startswith(("cfl_exceeded", "blew_up", "exceeded_L_max", "error"))
    if bad.any():  # a numerical stop is neither a decay nor a survival
        print(f"left out {int(bad.sum())} runs that stopped on a numerical failure: "
              + ", ".join(f"{k} x{v}" for k, v in d.status[bad].value_counts().items()))
        d = d[~bad]
    if d.empty:
        raise SystemExit("no usable runs")
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    style_plot(ax)
    for i, (name, g) in enumerate(d.groupby("folder", sort=True)):
        ev = g.tipped.values.astype(bool)
        t = np.where(ev, g.tip_strain, g.strain_end).astype(float)
        km, med = survival(t, ev)
        k = int(ev.sum())
        line = f"{name}: {k} of {len(g)} decayed"
        if k:
            t0 = t[ev].min()
            spread = (t - t0).sum()
            line += f", between strain {t[ev].min():.1f} and {t[ev].max():.1f}; KM median {med:.1f}"
            if spread > 0.05 * k:  # more than ~a twentieth of a strain unit per run
                r = k / spread
                line += f"; dead time {t0:.1f}, rate {r:.3g} per unit strain (mean lifetime after it {1 / r:.3g})"
            else:
                line += "; no spread in decay strain (deterministic decay)"
        else:
            line += f" by strain {t.min():.0f}-{t.max():.0f}; decay rate < {3 / t.sum():.2g} per unit strain (95%)"
        print(line)
        col = SERIES[i % len(SERIES)]
        ax.step(km[:, 0], km[:, 1], where="post", color=col, lw=1.6, label=name.split(":", 1)[-1])
        ax.plot([km[-1, 0], t.max()], [km[-1, 1]] * 2, color=col, lw=1.6, ls=":")  # censored tail
    ax.set_yscale("log")
    ax.set_xlabel("Hencky strain after the start", color=INK2, fontsize=9)
    ax.set_ylabel("fraction still structured (Kaplan–Meier)", color=INK2, fontsize=9)
    ax.set_title(f"Survival of the structured state (decayed: rms < {args.level:g} × initial)",
                 loc="left", color=INK, fontsize=9)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(args.out, facecolor=SURFACE)
    path = os.path.splitext(args.out)[0] + ".csv"
    d.to_csv(path, index=False)
    print(f"wrote {args.out} and {path}")


if __name__ == "__main__":
    main()
