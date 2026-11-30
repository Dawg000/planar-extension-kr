"""Is noise-driven tipping memoryless? Waiting-time statistics of a forcing-seed sweep.

  python escape_kr.py FORCE_CSV [--folder NAME] [--out escape.png]

FORCE_CSV is the .csv written by force_kr.py for a sweep over forcing_seed at one forcing
amplitude. Runs that did not tip are right-censored at their final strain. Printed:

  - the Kaplan-Meier survival S(strain) (fraction of runs not yet tipped) and its median;
  - a shifted exponential, S = exp(-r (strain - t0)) for strain > t0: the escape picture
    (a dead time t0, then a constant tipping rate r). Censored maximum likelihood gives
    r = (number tipped) / sum(strain_i - t0); t0 is taken as the first tipping strain
    (its maximum-likelihood value);
  - Weibull fits S = exp(-((strain - tw)/s)^k), unshifted (tw = 0) and shifted
    (tw = 0.8 t0: a shift equal to the first tipping strain makes the fit degenerate), each
    with a 95% profile-likelihood interval for k. k = 1 is memoryless (exponential); k > 1 means the
    tipping probability rises with time (an ageing, deterministic-like drift); k < 1 means
    it falls;
  - the largest gap between the Kaplan-Meier curve and the fitted exponential, next to the
    one-sample Kolmogorov-Smirnov 5% critical value for the number of runs (a rough
    guide: censoring and the fitted parameters make the true critical value smaller).

Writes OUT (survival curve with both fits) and prints the numbers.
"""

import argparse

import numpy as np
import pandas as pd
from scipy import optimize


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv")
    ap.add_argument("--folder", default=None, help="only rows of this folder (default: all)")
    ap.add_argument("--out", default="escape.png")
    args = ap.parse_args()

    d = pd.read_csv(args.csv)
    if args.folder:
        d = d[d.folder == args.folder]
    if d.forcing_amp.nunique() != 1:
        raise SystemExit(f"expected one forcing amplitude, found {sorted(d.forcing_amp.unique())}")
    tipped = d.tipped.astype(str).str.lower().eq("true").values
    t = np.where(tipped, d.tip_strain, d.strain_end).astype(float)
    n, k_t = len(t), int(tipped.sum())
    if k_t < 3:
        raise SystemExit(f"only {k_t} runs tipped: too few for a waiting-time fit")

    order = np.argsort(t)
    at_risk, S, km = n, 1.0, [(0.0, 1.0)]
    for ti, ei in zip(t[order], tipped[order]):
        if ei:
            S *= 1 - 1 / at_risk
            km.append((ti, S))
        at_risk -= 1
    km = np.array(km)
    below = km[km[:, 1] <= 0.5]
    median = below[0, 0] if len(below) else np.nan

    t0 = float(t[tipped].min())
    x = np.clip(t - t0, 1e-12, None)
    r = k_t / x.sum()

    def weibull(tw):
        y = t - tw

        def nll(lk, ls):
            k, s = np.exp(lk), np.exp(ls)
            return -(np.sum(tipped * (np.log(k / s) + (k - 1) * np.log(y / s))) - np.sum((y / s) ** k))

        fit = optimize.minimize(lambda p: nll(*p), [0.0, np.log(np.mean(y))])
        ks = np.linspace(0.2, 5, 400)
        prof = np.array([optimize.minimize_scalar(lambda ls: nll(np.log(kk), ls), bounds=(-5, 10),
                                                  method="bounded").fun for kk in ks])
        inside = ks[prof <= fit.fun + 1.92]
        if not inside.size:  # best k is far outside 0.2-5 (e.g. nearly identical waiting times)
            return (*np.exp(fit.x), np.nan, np.nan)
        return (*np.exp(fit.x), inside.min(), inside.max())

    w0 = weibull(0.0)
    tw = 0.8 * t0
    kw, sw, klo, khi = weibull(tw)
    gap = float(np.max(np.abs(km[1:, 1] - np.exp(-r * (km[1:, 0] - t0)))))
    crit = 1.36 / np.sqrt(n)

    A = d.forcing_amp.iloc[0]
    print(f"forcing_amp {A:g}: {k_t} of {n} runs tipped (others censored at strain {t[~tipped].min() if (~tipped).any() else np.nan:.0f})")
    print(f"  Kaplan-Meier median tipping strain {median:.1f}")
    print(f"  shifted exponential: dead time t0 = {t0:.1f}, rate r = {r:.4f} per unit strain "
          f"(mean wait after t0 {1 / r:.1f})")
    print(f"  Weibull, no shift: k = {w0[0]:.2f} (95% {w0[2]:.2f}-{w0[3]:.2f}), scale {w0[1]:.1f}")
    print(f"  Weibull, shift {tw:.1f}: k = {kw:.2f} (95% {klo:.2f}-{khi:.2f}), scale {sw:.1f}")
    print(f"  max |KM - exponential| = {gap:.3f} (KS 5% critical value for n = {n}: {crit:.2f})")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from viz_common import INK, INK2, MUTED, SERIES, SURFACE
    from viz_sweep import style_plot

    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    style_plot(ax)
    ax.step(km[:, 0], km[:, 1], where="post", color=INK, lw=1.6, label="Kaplan–Meier (runs not yet tipped)")
    cens = t[~tipped]
    if len(cens):
        ax.plot(cens, np.full(len(cens), km[-1, 1]), "|", ms=10, color=INK, label=f"{len(cens)} runs censored (did not tip)")
    tt = np.linspace(0, t.max() * 1.02, 300)
    ax.plot(tt, np.where(tt < t0, 1, np.exp(-r * (tt - t0))), color=SERIES[0], lw=1.4,
            label=f"dead time {t0:.0f} + exponential, mean wait {1 / r:.0f}")
    ax.plot(tt, np.where(tt < tw, 1, np.exp(-((np.clip(tt - tw, 0, None)) / sw) ** kw)), color=SERIES[1],
            lw=1.2, ls="--", label=f"Weibull shifted by {tw:.0f}, k = {kw:.2f} ({klo:.2f}–{khi:.2f})")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Hencky strain ε", color=INK2, fontsize=9)
    ax.set_ylabel("fraction of runs not yet tipped", color=INK2, fontsize=9)
    ax.set_title(f"Tipping times, forcing amplitude {A:g} ({n} seeds)", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper right")
    fig.text(0.01, 0.005, "Memoryless escape: survival falls exponentially after a dead time (Weibull k ≈ 1).",
             fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(args.out, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
