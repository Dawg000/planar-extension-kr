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

Crisis scaling (--crisis): near a boundary crisis the mean lifetime of the chaotic transient
diverges as T ~ |x_c - x|^(-gamma). With --crisis PARAM this fits that law across the
values of PARAM (one value per group of realisations):
  * T per value: dead time t0 + sum over all runs of (t - t0) / (number decayed), the
    maximum-likelihood mean of a shifted exponential with right-censored runs included;
    values with no decay give only a lower bound (T > t0 + sum t, plotted as arrows);
  * x_c and gamma by least squares on log T against log |x_c - x| (x_c scanned on a fine
    grid beyond the last value with decays, in the direction --toward), over the values in
    --fit-range; error bars from --boot resamplings of the runs within each value;
  * --as-Z converts a tau_R parameter to Z = 1/(3 tau_R) (tau_d = 1).
Inputs can be run folders or, with --csv-in, lifetime CSVs written earlier by this script
(columns folder, tipped, tip_strain, strain_end and the parameter). Example (Wi 10):

  python lifetime_kr.py --csv-in life_Z50_all.csv --crisis tau_R --as-Z --toward up \\
      --fit-range 21 29 --crisis-out crisis_Wi10.png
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


def mean_lifetime(t, event):
    """Shifted-exponential MLE with right censoring: (T, t0, k). T = t0 + sum(t - t0)/k,
    t0 = first decay; with no decay T is nan and the lower bound sum(t) is returned as t0."""
    t, event = np.asarray(t, float), np.asarray(event, bool)
    k = int(event.sum())
    if k == 0:
        return np.nan, float(t.sum()), 0
    t0 = float(t[event].min())
    return t0 + float(np.clip(t - t0, 0, None).sum()) / k, t0, k


def _fit_crisis(x, T, toward, x_last):
    """Least squares of log T = a - gamma log|x_c - x| with x_c scanned beyond x_last."""
    span = max(x.max() - x.min(), 1e-12)
    sgn = 1 if toward == "up" else -1
    best = None
    for dc in np.geomspace(1e-3 * span, 5 * span, 600):
        xc = x_last + sgn * dc
        dist = sgn * (xc - x)
        if np.any(dist <= 0):
            continue
        A = np.vstack([np.ones_like(x), -np.log(dist)]).T
        coef, res, *_ = np.linalg.lstsq(A, np.log(T), rcond=None)
        sse = float(((A @ coef - np.log(T)) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, xc, coef[1], coef[0])
    return best  # (sse, x_c, gamma, a)


def crisis(d, param, toward="up", fit_range=None, n_boot=1000, seed=0):
    """Mean lifetime per value of param, and the crisis fit with bootstrap intervals.
    Returns (table, fit dict or None)."""
    rows = []
    groups = {x: g for x, g in d.groupby(param)}
    for x, g in groups.items():
        ev = g.tipped.values.astype(bool)
        t = np.where(ev, g.tip_strain, g.strain_end).astype(float)
        T, t0, k = mean_lifetime(t, ev)
        rows.append(dict(x=x, n=len(g), decayed=k, T=T, t0=t0 if k else np.nan,
                         T_lower=t0 if not k else np.nan))
    tab = pd.DataFrame(rows).sort_values("x").reset_index(drop=True)
    use = tab[tab.decayed > 0]
    if fit_range is not None:
        use = use[(use.x >= fit_range[0]) & (use.x <= fit_range[1])]
    if len(use) < 3:
        return tab, None
    x = use.x.values.astype(float)
    x_last = x.max() if toward == "up" else x.min()
    sse, xc, gam, a = _fit_crisis(x, use["T"].values, toward, x_last)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        Tb = []
        for xv in x:
            g = groups[xv]
            idx = rng.integers(0, len(g), len(g))
            ev = g.tipped.values.astype(bool)[idx]
            t = np.where(ev, g.tip_strain.values[idx], g.strain_end.values[idx]).astype(float)
            Tb.append(mean_lifetime(t, ev)[0])
        Tb = np.array(Tb)
        if np.all(np.isfinite(Tb)):
            f = _fit_crisis(x, Tb, toward, x_last)
            if f:
                boots.append(f[1:3])
    boots = np.array(boots)
    fit = dict(x_c=xc, gamma=gam, a=a, n_points=len(x), rms_log=float(np.sqrt(sse / len(x))),
               x_c_ci=tuple(np.percentile(boots[:, 0], [16, 84])) if len(boots) else (np.nan, np.nan),
               gamma_ci=tuple(np.percentile(boots[:, 1], [16, 84])) if len(boots) else (np.nan, np.nan),
               n_boot=len(boots), toward=toward)
    return tab, fit


def read_csvs(paths, param, as_Z):
    d = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if param not in d:
        raise SystemExit(f"{param} not a column of the CSVs (have {list(d.columns)})")
    if as_Z:
        d["Z"] = (1 / (3 * d[param])).round(2)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--csv-in", nargs="+", help="lifetime CSVs written earlier (instead of folders)")
    ap.add_argument("--level", type=float, default=0.1, help="decayed: rms below this x its initial value")
    ap.add_argument("--out", default="lifetime.png")
    ap.add_argument("--crisis", metavar="PARAM", help="fit T ~ |x_c - x|^-gamma across values of PARAM")
    ap.add_argument("--as-Z", action="store_true", help="PARAM is tau_R: fit in Z = 1/(3 tau_R)")
    ap.add_argument("--toward", choices=("up", "down"), default="up",
                    help="lifetimes grow as PARAM (or Z) increases (up) or decreases (down) toward x_c")
    ap.add_argument("--fit-range", nargs=2, type=float, help="only values in [lo, hi] enter the fit")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--crisis-out", help="figure of T against PARAM with the fit")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.csv_in:
        if not args.crisis:
            raise SystemExit("--csv-in is for --crisis (survival curves need the run folders)")
        d = read_csvs(args.csv_in, args.crisis, args.as_Z)
        param = "Z" if args.as_Z else args.crisis
        return run_crisis(d, param, args, plt)

    from viz_common import INK, INK2, SERIES, SURFACE
    from viz_sweep import style_plot

    if not args.folders:
        raise SystemExit("give run folders, or --csv-in with --crisis")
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
    if args.crisis:
        if args.as_Z:
            d["Z"] = (1 / (3 * d[args.crisis])).round(2)
        run_crisis(d, "Z" if args.as_Z else args.crisis, args, plt)


def run_crisis(d, param, args, plt):
    tab, fit = crisis(d, param, args.toward, args.fit_range, args.boot)
    print(f"mean lifetime per {param} (shifted exponential, censored runs included):")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if fit is None:
        print("crisis fit: fewer than 3 values with decays in range; no fit")
    else:
        print(f"crisis fit over {fit['n_points']} values: {param}_c = {fit['x_c']:.4g} "
              f"(16-84%: {fit['x_c_ci'][0]:.4g}-{fit['x_c_ci'][1]:.4g}), gamma = {fit['gamma']:.3g} "
              f"({fit['gamma_ci'][0]:.3g}-{fit['gamma_ci'][1]:.3g}), rms log residual {fit['rms_log']:.2f}, "
              f"{fit['n_boot']} bootstrap fits")
    if args.crisis_out:
        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ok = tab[tab.decayed > 0]
        lo = tab[tab.decayed == 0]
        ax.plot(ok.x, ok["T"], "o", color="#1f4e9c", ms=5, label="mean lifetime")
        if len(lo):
            ax.plot(lo.x, lo.T_lower, "^", color="white", mec="#1f4e9c", ms=6, label="no decay (lower bound)")
        if fit:
            sgn = 1 if fit["toward"] == "up" else -1
            xs = np.linspace(ok.x.min(), fit["x_c"] - sgn * 1e-3 * abs(fit["x_c"]), 200)
            dist = sgn * (fit["x_c"] - xs)
            ax.plot(xs, np.exp(fit["a"]) * dist ** -fit["gamma"], color="k", lw=0.9, ls="--",
                    label=f"fit: {param}_c = {fit['x_c']:.3g}, γ = {fit['gamma']:.2g}")
            ax.axvline(fit["x_c"], color="0.6", lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_xlabel(param)
        ax.set_ylabel("mean lifetime (strain)")
        ax.legend(frameon=False, fontsize=7)
        fig.savefig(args.crisis_out, dpi=300, bbox_inches="tight")
        tab.to_csv(os.path.splitext(args.crisis_out)[0] + ".csv", index=False)
        print(f"wrote {args.crisis_out}")
    return tab, fit


if __name__ == "__main__":
    main()
