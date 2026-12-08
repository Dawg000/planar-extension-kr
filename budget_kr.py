"""Budget of the conformation fluctuation: which terms of the Rolie-Poly equation make it
grow or decay (needs --save-fields; L_max = 0, non-log runs).

  python budget_kr.py SWEEP_DIR --cases 0 1 2 [--out budget.png]

For each saved frame, with C = <C> + c (c the fluctuation about the cell mean) and the
perturbation velocity v from the Stokes solve (exact at Re = 0), the size of the fluctuation
E = 1/2 <c:c> (c:c = cxx^2 + 2 cxy^2 + cyy^2 + czz^2, <> the cell average) changes as

    dE/dt = <c : T>  summed over the terms T of dc/dt:

  base        k0 c + c k0^T, k0 = diag(eps_dot, -eps_dot): the imposed extension stretching
              the fluctuation itself (passive: needs no perturbation flow)
  feedback    k' <C> + <C> k'^T, k' = grad v: the perturbation flow, driven by the
              fluctuation's own stress, deforming the mean conformation (the elastic
              coupling; it vanishes if the stress is not allowed to drive a flow)
  reptation   -c / lam
  retraction  the rest of the relaxation (chain retraction + CCR), fluctuation part
  nl_stretch  k' c + c k'^T (nonlinear: fluctuation flow acting on the fluctuation)
  advection   -v . grad c (redistributes; averages to ~0 for incompressible v)
  diffusion   D lap c

Each is reported as a growth rate per unit strain, sigma_T = <c:T> / (2 E eps_dot), so
the terms add up to d ln(rms) / d(strain), rms = sqrt(2E). `check` is that rate measured by
finite differences between saved frames; it should match `sum` up to the frame spacing.
Products are formed on the lattice grid with the solver's 2/3-rule mask, as in the solver.

Writes OUT (one panel per case: rates against strain, with ln rms above) and OUT.csv (all
frames), and prints the strain-averaged rates over the growth phase (start to the peak of
rms, or to saturation; frames before --skip-strain, default 0.1, left out: the initial random
noise's stretch part retracts at once) and, if present, the phase after the peak.
"""

import argparse
import csv
import os

import numpy as np

from fields_kr import load_frames, perturbation_velocity_hat
from kr_solver import XX, XY, YY, ZZ, relaxation, upper_convected
from viz_sweep import case_params, load_sweep

TERMS = ("base", "feedback", "reptation", "retraction", "nl_stretch", "advection", "diffusion")
W = np.array([1.0, 2.0, 1.0, 1.0])  # c:c weights for (xx, xy, yy, zz)


def contract(a, b):
    """<a : b> for (4, N, N) symmetric-tensor fields stored as (xx, xy, yy, zz)."""
    return float(np.einsum("c,cij,cij->", W, a, b) / a[0].size)


def frame_budget(frames, p, f):
    c = frames["dC"][f].astype(float)
    c -= c.mean(axis=(1, 2), keepdims=True)
    m = frames["mean"][f]
    A = frames["lattice"][f]
    N = c.shape[-1]
    n = np.fft.fftfreq(N, 1.0 / N)
    n1, n2 = np.meshgrid(n, n, indexing="ij")
    keep = (np.abs(n1) <= N // 3) & (np.abs(n2) <= N // 3)

    def masked(T):  # the solver zeroes the rhs outside the 2/3-rule modes
        Th = np.fft.fft2(T)
        Th[:, ~keep] = 0
        return np.fft.ifft2(Th).real

    kx, ky, vxh, vyh = perturbation_velocity_hat(c, A, p.G, p.eta_s)
    d = lambda k, vh: np.fft.ifft2(1j * k * vh).real
    kap1 = (d(kx, vxh), d(ky, vxh), d(kx, vyh), d(ky, vyh))
    ed = p.eps_dot
    kap0 = (ed, 0.0, 0.0, -ed)
    Cm = m.reshape(4, 1, 1) * np.ones_like(c)
    C = Cm + c

    T = {}
    T["base"] = upper_convected(c, kap0)
    T["feedback"] = upper_convected(Cm, kap1)
    T["nl_stretch"] = upper_convected(c, kap1)
    R = relaxation(C, p)
    T["reptation"] = -c / p.lam
    T["retraction"] = R - R.mean(axis=(1, 2), keepdims=True) + c / p.lam
    ch = np.fft.fft2(c)
    vx, vy = np.fft.ifft2(vxh).real, np.fft.ifft2(vyh).real
    T["advection"] = -(vx * np.fft.ifft2(1j * kx * ch).real + vy * np.fft.ifft2(1j * ky * ch).real)
    T["diffusion"] = -p.D * np.fft.ifft2((kx**2 + ky**2) * ch).real

    E = 0.5 * contract(c, c)
    rates = {k: contract(c, masked(v)) / (2 * E * ed) for k, v in T.items()}
    return E, rates


def growth_phase_end(strain, rms):
    """Index of the end of the growth phase: the peak of rms, or the first frame within 10%
    of it (a saturating run levels off)."""
    k = int(np.argmax(rms))
    return int(np.argmax(rms >= 0.9 * rms[k])) if k > 0 else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--cases", type=int, nargs="+", required=True)
    ap.add_argument("--out", default=None, help="figure path (default FOLDER/figures/budget.png)")
    ap.add_argument("--skip-strain", type=float, default=0.1,
                    help="leave out frames before this strain from the phase averages: the random "
                    "initial noise has a stretch part that retracts at once (large, short-lived rates)")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from viz_common import GRID, INK, INK2, MUTED, SERIES, SURFACE
    from viz_sweep import style_plot

    config, rows, _ = load_sweep(args.folder)
    out = args.out or os.path.join(args.folder, "figures", "budget.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    table = []
    fig, axes = plt.subplots(2, len(args.cases), figsize=(4.6 * len(args.cases), 6.2), dpi=150,
                             sharex="col", gridspec_kw=dict(height_ratios=(1, 2.4)), squeeze=False)
    fig.patch.set_facecolor(SURFACE)

    for j, c in enumerate(args.cases):
        p = case_params(config, rows[c])
        if p.L_max or p.log_conformation or p.model != "rolie_poly":
            raise SystemExit(f"case {c}: only rolie_poly with L_max = 0 and log_conformation = false")
        fr = load_frames(args.folder, c)
        s = fr["strain"]
        res = [frame_budget(fr, p, f) for f in range(len(s))]
        E = np.array([r[0] for r in res])
        rates = {k: np.array([r[1][k] for r in res]) for k in TERMS}
        total = sum(rates.values())
        rms = np.sqrt(2 * E)
        lr = np.log(rms)
        check = np.full_like(s, np.nan)
        check[1:-1] = (lr[2:] - lr[:-2]) / (s[2:] - s[:-2])
        for i in range(len(s)):
            table.append(dict(case=c, strain=s[i], rms=rms[i], **{k: rates[k][i] for k in TERMS},
                              sum=total[i], check=check[i]))

        wd, wr = p.eps_dot * p.lam, p.eps_dot * p.tau_R
        print(f"\ncase {c}: Wi_d = {wd:.3g}, Wi_R = {wr:.3g}, amp = {rows[c].get('amp', float('nan')):g}, "
              f"status {rows[c]['status']}; rms {rms[0]:.2g} -> peak {rms.max():.2g} at strain "
              f"{s[np.argmax(rms)]:.2f}")
        ok = np.isfinite(check)
        print(f"  check: sum vs finite-difference rate, median |difference| "
              f"{np.median(np.abs(total[ok] - check[ok])):.3f} per unit strain "
              f"(typical |rate| {np.median(np.abs(check[ok])):.2f})")
        k_end = growth_phase_end(s, rms)
        k0 = int(np.argmax(s >= args.skip_strain))  # skip the initial adjustment of the noise
        phases = [("growth", slice(k0, k_end + 1))]
        if k_end < len(s) - 3:
            phases.append(("after peak", slice(k_end, len(s))))
        for name, sl in phases:
            if sl.stop - sl.start < 2:
                continue
            ss = s[sl]
            avg = {k: np.trapezoid(rates[k][sl], ss) / (ss[-1] - ss[0]) for k in TERMS}
            parts = "  ".join(f"{k} {v:+.2f}" for k, v in avg.items())
            print(f"  {name} (strain {ss[0]:.2f}-{ss[-1]:.2f}), mean rate per unit strain: {parts}"
                  f"  | sum {sum(avg.values()):+.2f}")

        a0, a1 = axes[0, j], axes[1, j]
        for a in (a0, a1):
            style_plot(a)
        a0.plot(s, rms / rms[0], color=INK, lw=1.4)
        a0.set_yscale("log")
        a0.set_ylabel("rms / rms(0)", color=INK2, fontsize=8)
        a0.set_title(f"case {c}: Wi_d {wd:.3g}, Wi_R {wr:.3g}, amp {rows[c].get('amp', float('nan')):g}",
                     color=INK, fontsize=9, loc="left")
        a0.axvline(s[k_end], color=MUTED, ls=":", lw=1)
        a1.axvline(s[k_end], color=MUTED, ls=":", lw=1)
        a1.axhline(0, color=GRID, lw=1)
        for i, k in enumerate(TERMS):
            a1.plot(s, rates[k], color=SERIES[i], lw=1.6, label=k)
        a1.plot(s, total, color=INK, lw=1.2, ls="--", label="sum")
        a1.plot(s[ok], check[ok], "o", ms=2.5, color=INK, mfc="none", mew=0.7,
                label="measured d ln rms/dε")
        a1.set_xlabel("Hencky strain ε", color=INK2, fontsize=9)
        a1.set_ylabel("contribution to d ln rms / dε", color=INK2, fontsize=8)
        lim = np.nanpercentile(np.abs(np.concatenate([rates[k] for k in TERMS])), 98)
        a1.set_ylim(-1.15 * lim, 1.15 * lim)
        if j == 0:
            a1.legend(frameon=False, fontsize=7, labelcolor=INK2, ncol=2, loc="lower left")

    fig.text(0.01, 0.005, "Terms of dc/dt projected on the fluctuation c = C − ⟨C⟩. Dotted line: end of the "
             "growth phase. base: extension stretching c; feedback: flow driven by c deforming ⟨C⟩.",
             fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, facecolor=SURFACE)
    csv_path = os.path.splitext(out)[0] + ".csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"\nwrote {out} and {csv_path}")


if __name__ == "__main__":
    main()
