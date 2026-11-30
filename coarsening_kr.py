"""Do the saturated structures coarsen? Length scales of a stress field against strain, from
saved fields (--save-fields).

  python coarsening_kr.py SWEEP_DIR:CASE [SWEEP_DIR:CASE ...] [--field txx] [--out coarsening.png]

For every frame, with E(k) = |f_hat(k)|^2 of the fluctuation f of --field (any name
field_frames knows: txx, txy, tyy, stretch, ...) over the physical wavevectors of the
current KR lattice (k = 0 left out):

  L_mean   2 pi / k_mean, k_mean = sum |k| E / sum E: the energy-weighted size of the
           structures (the scale that grows if they coarsen)
  l_grad   sqrt(<f^2> / <|grad f|^2>) = 1 / sqrt(sum k^2 E / sum E): the gradient (Taylor)
           length, set by the sharpest edges (expected ~ sqrt(D / eps_dot) if diffusion
           against compression sets it)
  box_frac share of the variance in the lowest shell, |k| <= 1.5 * 2 pi / Lbox: how much of
           the field sits at the scale of the box

Coarsening would show as L_mean growing with strain (and box_frac rising towards 1);
a statistically steady state as both flat. Each case's saturated window (from where rms
first reaches half its median over the last third, plus --skip-strain, default 2) is split
into thirds; the printed table gives the window means, the first-to-last-third ratio of
L_mean, and the fitted d ln L_mean / d(strain) with a 95% interval from a moving-block
bootstrap (blocks of one KR period, since consecutive frames are correlated). A box-free
length must also scale as sqrt(D) across cases at fixed rate (the only other lengths are
the box and the grid); the right panel shows the window means against D with that slope.

Writes OUT (left: L_mean and l_grad against strain per case; right: window means against
D) and OUT.csv (all frames).
"""

import argparse
import csv
import os

import numpy as np

from fields_kr import field_frames, load_frames
from kr_solver import kr_lattice
from viz_sweep import case_params, load_sweep


def frame_scales(f, A, Lbox):
    N = f.shape[-1]
    n = np.fft.fftfreq(N, 1.0 / N)
    n1, n2 = np.meshgrid(n, n, indexing="ij")
    B = 2 * np.pi * np.linalg.inv(A).T
    k = np.hypot(B[0, 0] * n1 + B[0, 1] * n2, B[1, 0] * n1 + B[1, 1] * n2)
    E = np.abs(np.fft.fft2(f - f.mean())) ** 2
    E[0, 0] = 0
    tot = E.sum()
    return (2 * np.pi * tot / (k * E).sum(), np.sqrt(tot / (k**2 * E).sum()),
            E[(k > 0) & (k <= 1.5 * 2 * np.pi / Lbox)].sum() / tot)


def window(strain, rms, skip):
    ref = np.median(rms[strain >= strain[-1] - (strain[-1] - strain[0]) / 3])
    k = int(np.argmax(rms >= 0.5 * ref))
    return np.where(strain >= strain[k] + skip)[0]


def block_bootstrap_slope(x, y, block, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = len(x)
    nb = max(1, int(np.ceil(m / block)))
    starts_max = max(1, m - block + 1)
    out = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s, min(s + block, m)) for s in rng.integers(0, starts_max, nb)])[:m]
        out.append(np.polyfit(x[idx], y[idx], 1)[0])
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cases", nargs="+", metavar="SWEEP_DIR:CASE")
    ap.add_argument("--field", default="txx")
    ap.add_argument("--skip-strain", type=float, default=2.0)
    ap.add_argument("--out", default="coarsening.png")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from viz_common import INK, INK2, MUTED, SERIES, SURFACE
    from viz_sweep import style_plot

    rows, summary, spans = [], [], []
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.4), dpi=150, gridspec_kw=dict(width_ratios=(1.7, 1)))
    fig.patch.set_facecolor(SURFACE)
    for a in (a1, a2):
        style_plot(a)
    print(f"field {args.field}; window means over the saturated window; slope = d ln L_mean / d strain "
          f"(95% block-bootstrap interval)")
    print(f"{'case':28s} {'D':>8s} {'dl/dx':>5s} {'window':>11s} {'L_mean':>7s} {'l_grad':>7s} "
          f"{'box':>5s} {'L last/first third':>19s} {'slope':>8s} {'95% interval':>18s}")
    for i, spec in enumerate(args.cases):
        folder, _, c = spec.rpartition(":")
        c = int(c)
        config, rws, _ = load_sweep(folder)
        p = case_params(config, rws[c])
        fr = load_frames(folder, c)
        s = fr["strain"]
        f = field_frames(fr, p, args.field)
        sc = np.array([frame_scales(f[j], fr["lattice"][j], p.Lbox) for j in range(len(s))])
        Lm, lg, bf = sc.T
        rms = f.reshape(len(s), -1).std(axis=1)
        sel = window(s, rms, args.skip_strain)
        name = f"{os.path.basename(folder.rstrip('/'))}:{c}"
        for j in range(len(s)):
            rows.append(dict(case=name, D=p.D, strain=s[j], rms=rms[j], L_mean=Lm[j], l_grad=lg[j],
                             box_frac=bf[j], in_window=j in set(sel)))
        thirds = np.array_split(sel, 3)
        ratio = Lm[thirds[2]].mean() / Lm[thirds[0]].mean()
        slope = np.polyfit(s[sel], np.log(Lm[sel]), 1)[0]
        per = kr_lattice(p.kr_lattice).eps_p
        dstr = np.median(np.diff(s))
        lo, hi = block_bootstrap_slope(s[sel], np.log(Lm[sel]), max(2, int(round(per / dstr))))
        dl = np.sqrt(p.D / p.eps_dot) * p.N / p.Lbox
        print(f"{name:28s} {p.D:8.2g} {dl:5.2f} {s[sel[0]]:5.1f}-{s[sel[-1]]:5.1f} {Lm[sel].mean():7.3f} "
              f"{lg[sel].mean():7.4f} {bf[sel].mean():5.2f} {ratio:19.2f} {slope:+8.4f} "
              f"[{lo:+.4f}, {hi:+.4f}]")
        summary.append((p.D, p.eps_dot, Lm[sel].mean(), lg[sel].mean(), dl))
        col = SERIES[i % len(SERIES)]
        a1.plot(s, Lm, color=col, lw=1.3, label=f"D = {p.D:.2g}" + ("" if dl >= 2 else " (under-resolved)"))
        a1.plot(s, lg, color=col, lw=0.9, ls=":")
        spans.append((s[sel[0]], s[sel[-1]]))
    a1.axvspan(max(x[0] for x in spans), min(x[1] for x in spans), color=MUTED, alpha=0.06, lw=0)
    a1.set_yscale("log")
    a1.set_xlabel("Hencky strain ε", color=INK2, fontsize=9)
    a1.set_ylabel("length (cell side = 1)", color=INK2, fontsize=9)
    a1.set_title(f"{args.field}: L_mean (solid) and gradient length l_grad (dotted)", color=INK, fontsize=10, loc="left")
    a1.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper center", ncol=3,
              bbox_to_anchor=(0.5, -0.13))

    D = np.array([x[0] for x in summary])
    ed = summary[0][1]
    Lw = np.array([x[2] for x in summary])
    lw_ = np.array([x[3] for x in summary])
    res = np.array([x[4] for x in summary]) >= 2
    a2.plot(D[res], Lw[res], "o", color=SERIES[0], label="L_mean (window mean)")
    a2.plot(D[res], lw_[res], "s", color=SERIES[1], label="l_grad (window mean)")
    a2.plot(D[~res], Lw[~res], "o", mfc="none", color=SERIES[0])
    a2.plot(D[~res], lw_[~res], "s", mfc="none", color=SERIES[1], label="open: √(D/ε̇)/dx < 2")
    Dl = np.geomspace(D.min() / 1.3, D.max() * 1.3, 20)
    if res.sum() >= 2:
        for y, col in ((Lw, SERIES[0]), (lw_, SERIES[1])):
            b = np.polyfit(np.log(D[res]), np.log(y[res]), 1)
            a2.plot(Dl, np.exp(np.polyval(b, np.log(Dl))), color=col, lw=1, alpha=0.7)
            a2.text(Dl[-1], np.exp(np.polyval(b, np.log(Dl[-1]))), f" D^{b[0]:.2f}", color=INK2, fontsize=8, va="center")
            print(f"exponent vs D (resolved cases): {'L_mean' if y is Lw else 'l_grad'} ∝ D^{b[0]:.2f}")
        a2.plot(Dl, lw_[res].mean() * np.sqrt(Dl / np.exp(np.log(D[res]).mean())), color=MUTED, ls="--", lw=1,
                label="slope ½ (box-free)")
    a2.set_xscale("log")
    a2.set_yscale("log")
    a2.set_xlabel("stress diffusivity D", color=INK2, fontsize=9)
    a2.set_title("Saturated-window means against D", color=INK, fontsize=10, loc="left")
    a2.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper left")
    fig.text(0.01, 0.005, f"ε̇ = {ed:g}; physical wavevectors of the current KR lattice each frame. Shading: saturated window common to all cases.",
             fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(args.out, facecolor=SURFACE)
    csv_path = os.path.splitext(args.out)[0] + ".csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out} and {csv_path}")


if __name__ == "__main__":
    main()
