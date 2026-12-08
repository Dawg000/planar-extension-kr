"""Which state variable carries the contrast in a saturated state, and is it two-state?
(needs --save-fields).

  python contrast_kr.py SWEEP_DIR:CASE [SWEEP_DIR:CASE ...] [--skip-strain S] [--out contrast.png]

For each case, every saved frame in the saturated window is turned into point values of:

  stretch    chain stretch lambda = sqrt(tr C / 3)
  aniso      s1 - s2, principal stress difference / G (what birefringence measures)
  order      (s1 - s2) / (s1 + s2), orientation with the stretch divided out
  misalign   angle from the local extension axis of D to the major axis of S (degrees)
  ext_rate   d1 / eps_dot, local extension rate over the imposed one (local Wi_R / Wi_R)
  xi         flow type, +1 pure extension, 0 simple shear, -1 rotation

(full values, not fluctuations; see fields_kr), pooled over points and frames. Printed:
mean, sd, sd/|mean| (relative contrast, for the positive quantities), the 1-99% range,
skewness, excess kurtosis and the bimodality coefficient BC = (skew^2 + 1) / (kurt + 3).

Two-state test. BC > 5/9 is the usual bimodality hint, but a smooth sinusoidal modulation
also gives two histogram peaks (BC = 2/3), so BC alone cannot separate coexisting states
from a modulated field. Each frame is therefore compared with surrogates that keep its
power spectrum and randomise the Fourier phases (a Gaussian random field with the same
length scales). The data's BC and kurtosis are reported next to the surrogates' (mean of
--surrogates draws). Two coexisting states with sharp interfaces show up as BC well above
the surrogate and negative kurtosis (flat-topped, two-peaked); a value close to the
surrogate means the field is no more two-state than random structure with its spectrum.
Per-frame values are also given (median over frames), since pooling frames whose mean
drifts can itself make a histogram two-peaked.

Saturated window: from the first frame where rms(C - <C>) reaches half its median over
the last third of the run, plus --skip-strain (default 1), to the end.

Writes OUT (one panel per variable: histograms of the standardised values per case, log
density, with the surrogate in grey) and OUT.csv.
"""

import argparse
import csv
import os

import numpy as np

from fields_kr import flow_fields, load_frames, stretch_field
from viz_sweep import case_params, load_sweep

VARS = ("stretch", "aniso", "order", "misalign", "ext_rate", "xi")
POSITIVE = {"stretch", "aniso", "order", "ext_rate"}  # sd/|mean| is meaningful
LABEL = {
    "stretch": "λ (chain stretch)",
    "aniso": "s₁ − s₂ (stress anisotropy)",
    "order": "(s₁ − s₂)/(s₁ + s₂) (orientation)",
    "misalign": "χ_S − χ_D (deg)",
    "ext_rate": "d₁/ε̇ (local extension rate)",
    "xi": "ξ (flow type)",
}


def frame_values(frames, p, f):
    """Point values of every VARS field for frame f, on the lattice grid."""
    N = frames["dC"].shape[-1]
    ff = flow_fields(frames, p, f, {"aniso", "order", "misalign", "wi", "xi"}, N)
    return {
        "stretch": stretch_field({**frames, "dC": frames["dC"][f : f + 1],
                                  "mean": frames["mean"][f : f + 1]}, p)[0],
        "aniso": ff["aniso"] + ff["aniso_mean"],
        "order": ff["order"] + ff["order_mean"],
        "misalign": ff["misalign"],
        "ext_rate": ff["wi"] + 1,
        "xi": ff["xi"],
    }


def moments(x):
    x = np.asarray(x, float).ravel()
    m, sd = x.mean(), x.std()
    z = (x - m) / sd if sd > 0 else x * 0
    skew, kurt = float((z**3).mean()), float((z**4).mean() - 3)
    return dict(mean=float(m), sd=float(sd), skew=skew, kurt=kurt,
                bc=(skew**2 + 1) / (kurt + 3), p1=float(np.percentile(x, 1)),
                p99=float(np.percentile(x, 99)))


def surrogate(x, rng):
    """Same power spectrum and mean, random Fourier phases (Hermitian, so real)."""
    F = np.fft.fft2(x - x.mean())
    R = np.fft.fft2(rng.standard_normal(x.shape))
    R /= np.where(np.abs(R) > 0, np.abs(R), 1)
    return x.mean() + np.fft.ifft2(np.abs(F) * R).real


def saturated_window(frames, skip):
    c = frames["dC"][:, :3].astype(float)
    rms = np.sqrt(((c - c.mean(axis=(2, 3), keepdims=True)) ** 2).mean(axis=(1, 2, 3)))
    s = frames["strain"]
    ref = np.median(rms[s >= s[-1] - (s[-1] - s[0]) / 3])
    k = int(np.argmax(rms >= 0.5 * ref))
    sel = np.where(s >= s[k] + skip)[0]
    return sel, s[k], rms


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cases", nargs="+", metavar="SWEEP_DIR:CASE")
    ap.add_argument("--skip-strain", type=float, default=1.0)
    ap.add_argument("--surrogates", type=int, default=3)
    ap.add_argument("--out", default="contrast.png")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from viz_common import INK, INK2, MUTED, SERIES, SURFACE
    from viz_sweep import style_plot

    rng = np.random.default_rng(0)
    rows, hists = [], {v: [] for v in VARS}
    bins = np.linspace(-4.5, 4.5, 91)
    sur_hist = {v: np.zeros(len(bins) - 1) for v in VARS}
    for i, spec in enumerate(args.cases):
        folder, _, c = spec.rpartition(":")
        c = int(c)
        config, rws, _ = load_sweep(folder)
        p = case_params(config, rws[c])
        fr = load_frames(folder, c)
        sel, s_sat, rms = saturated_window(fr, args.skip_strain)
        if len(sel) < 3:
            raise SystemExit(f"{spec}: fewer than 3 frames in the saturated window "
                             f"(saturates at strain {s_sat:.2f}, run ends at {fr['strain'][-1]:.2f})")
        vals = {v: [] for v in VARS}
        per_frame = {v: {"bc": [], "kurt": [], "sbc": [], "skurt": []} for v in VARS}
        for f in sel:
            fv = frame_values(fr, p, f)
            for v in VARS:
                x = fv[v]
                vals[v].append(x)
                m = moments(x)
                ms = [moments(surrogate(x, rng)) for _ in range(args.surrogates)]
                per_frame[v]["bc"].append(m["bc"])
                per_frame[v]["kurt"].append(m["kurt"])
                per_frame[v]["sbc"].append(np.mean([q["bc"] for q in ms]))
                per_frame[v]["skurt"].append(np.mean([q["kurt"] for q in ms]))
                sx = surrogate(x, rng)
                sur_hist[v] += np.histogram((sx - x.mean()) / x.std(), bins)[0]
        wd, wr = p.eps_dot * p.lam, p.eps_dot * p.tau_R
        name = f"{os.path.basename(folder.rstrip('/'))}:{c}"
        print(f"\n{name}  (Wi_d {wd:.3g}, Wi_R {wr:.3g}, amp {rws[c].get('amp', float('nan')):g}); saturated from strain "
              f"{s_sat:.2f}, window {fr['strain'][sel[0]]:.2f}-{fr['strain'][sel[-1]]:.2f} "
              f"({len(sel)} frames), rms(C - <C>) {np.median(rms[sel]):.3g}")
        print(f"  {'variable':9s} {'mean':>9s} {'sd':>9s} {'sd/mean':>8s} {'1%':>9s} {'99%':>9s} "
              f"{'skew':>6s} {'kurt':>6s} {'BC':>5s} | per frame: {'BC':>5s} {'surr':>5s} {'kurt':>6s} {'surr':>6s}")
        for v in VARS:
            x = np.stack(vals[v])
            m = moments(x)
            pf = {k: float(np.median(a)) for k, a in per_frame[v].items()}
            rel = m["sd"] / abs(m["mean"]) if v in POSITIVE else np.nan
            print(f"  {v:9s} {m['mean']:9.4g} {m['sd']:9.3g} {rel:8.3g} {m['p1']:9.4g} {m['p99']:9.4g} "
                  f"{m['skew']:+6.2f} {m['kurt']:+6.2f} {m['bc']:5.2f} | {pf['bc']:15.2f} {pf['sbc']:5.2f} "
                  f"{pf['kurt']:+6.2f} {pf['skurt']:+6.2f}")
            rows.append(dict(case=name, Wi_d=wd, Wi_R=wr, amp=rws[c].get("amp", float("nan")), variable=v, **m,
                             rel_sd=rel, bc_frame=pf["bc"], bc_surrogate=pf["sbc"],
                             kurt_frame=pf["kurt"], kurt_surrogate=pf["skurt"]))
            z = (x - m["mean"]) / m["sd"]
            h, _ = np.histogram(z, bins, density=True)
            hists[v].append((name, h))

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    centres = 0.5 * (bins[1:] + bins[:-1])
    for ax, v in zip(axes.ravel(), VARS):
        style_plot(ax)
        sh = sur_hist[v] / (sur_hist[v].sum() * (bins[1] - bins[0]))
        ax.plot(centres, sh, color=MUTED, lw=2.2, alpha=0.6, label="same spectrum, random phases")
        for k, (name, h) in enumerate(hists[v]):
            ax.plot(centres, np.where(h > 0, h, np.nan), color=SERIES[k], lw=1.5, label=name)
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1.5)
        ax.set_title(LABEL[v], color=INK, fontsize=9, loc="left")
        ax.set_xlabel("(value − mean) / sd", color=INK2, fontsize=8)
    axes[0, 0].set_ylabel("density", color=INK2, fontsize=8)
    axes[1, 0].set_ylabel("density", color=INK2, fontsize=8)
    axes[0, 0].legend(frameon=False, fontsize=7, labelcolor=INK2, loc="lower center")
    fig.text(0.01, 0.005, "Point values pooled over the saturated window of each case. Two coexisting states "
             "would give two separated peaks; grey: a random field with the same power spectrum.",
             fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(args.out, facecolor=SURFACE)
    csv_path = os.path.splitext(args.out)[0] + ".csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.out} and {csv_path}")


if __name__ == "__main__":
    main()
