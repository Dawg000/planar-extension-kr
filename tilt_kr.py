"""Stripe tilt of a saturated run, from the power spectrum and from the autocorrelation.

  python tilt_kr.py RUN [RUN ...] [--field stretch] [--window 0.5:1] [--out tilt_stretch.json]

RUN is SWEEP_DIR:CASE (e.g. z50_jdp_params_s0:0). The tilt phi is the angle of the stripe
direction from the extension axis: the wavevector angle minus 90 degrees, folded onto [0, 90]
by the x -> -x mirror symmetry (the +phi and -phi domains are equally common).

Spectrum: each frame's power is normalised to 1 and binned in phi (1-degree bins) within bands
of |k| l_D, l_D = sqrt(D / eps_dot); the band histograms are summed over frames and divided by
the number of frames, so each band's histogram integrates to the fraction of the variance in
that band. The peak is taken after a Gaussian smoothing of 1.5 degrees.

Autocorrelation: the frame-averaged autocorrelation in physical space (structure_kr's
physical_acf, every second frame), averaged in 1-degree phi bins over rings at
r = 1, 2, 4, ... l_D (ring width r/1.25 to 1.25 r) out to half the cell side. At small r the
ring is dominated by the central lobe, which lies along the extension axis; read the tilt
off the large rings.

Writes one JSON entry per run (the plotting script is prl_sm_tilt.py) and prints a summary.
"""

import argparse
import json
import math

import numpy as np

import structure_kr as S
from fields_kr import field_frames, load_frames
from fourier_kr import frame_power, parse_window
from viz_sweep import case_params, load_sweep

BANDS = [(0.0, 0.15), (0.15, 0.3), (0.3, 0.6), (0.6, 1.2), (1.2, 2.4)]
EDGES = np.arange(0.0, 90.5, 1.0)
CENTRES = 0.5 * (EDGES[1:] + EDGES[:-1])


def fold_tilt(theta_deg):
    """Wavevector angle -> stripe tilt from the extension axis, folded onto [0, 90].
    (A stripe direction at angle a is passed as a + 90.)"""
    return np.abs(theta_deg % 180.0 - 90.0)


def smoothed_peak(h, sig=1.5):
    k = np.arange(-4 * sig, 4 * sig + 1.0, 1.0)
    g = np.exp(-0.5 * (k / sig) ** 2)
    hs = np.convolve(h, g / g.sum(), "same")
    return float(CENTRES[int(np.argmax(hs))])


def analyse(folder, case, field, window):
    config, rows, _ = load_sweep(folder)
    p = case_params(config, rows[case])
    fr = load_frames(folder, case)
    e = fr["strain"]
    sel = (e >= window[0] * e[-1] - 1e-9) & (e <= window[1] * e[-1] + 1e-9)
    F = field_frames(fr, p, field)[sel]
    lat = fr["lattice"][sel]
    lD = math.sqrt(p.D / p.eps_dot)
    L = math.sqrt(abs(np.linalg.det(lat[0])))

    hists = np.zeros((len(BANDS) + 1, len(CENTRES)))  # last row: all |k|
    for f, A in zip(F, lat):
        kx, ky, P = frame_power(f, A)
        P = P / P.sum()
        kl = np.hypot(kx, ky) * lD
        phi = fold_tilt(np.degrees(np.arctan2(ky, kx)))
        for i, (lo, hi) in enumerate(BANDS):
            m = (kl >= lo) & (kl < hi)
            hists[i] += np.histogram(phi[m], EDGES, weights=P[m])[0]
        hists[-1] += np.histogram(phi, EDGES, weights=P)[0]
    hists /= len(F)

    bands = []
    for (lo, hi), h in zip(BANDS + [(0.0, math.inf)], hists):
        frac = float(h.sum())
        bands.append(dict(lo=lo, hi=hi, frac=frac, peak=smoothed_peak(h) if frac > 0 else None,
                          hist=[float(v) for v in h]))

    hw = 0.5 * L
    cen, C = S.physical_acf(F[::2], lat[::2], half_width=hw, h=L / 256)
    RX, RY = np.meshgrid(cen, cen, indexing="ij")
    R = np.hypot(RX, RY)
    phiC = fold_tilt(np.degrees(np.arctan2(RY, RX)) + 90.0)  # direction of r, not a wavevector
    rings = []
    r0 = lD
    while 1.25 * r0 <= hw:
        on = (R >= r0 / 1.25) & (R <= 1.25 * r0) & np.isfinite(C)
        prof = np.full(len(CENTRES), np.nan)
        for j, a in enumerate(EDGES[:-1]):
            m = on & (phiC >= a) & (phiC < a + 1.0)
            if m.any():
                prof[j] = C[m].mean()
        tilt = smoothed_peak(np.nan_to_num(prof, nan=-1.0))
        rings.append(dict(r=float(r0), r_over_lD=float(r0 / lD), tilt=tilt, C=float(np.nanmax(prof))))
        r0 *= 2.0

    return dict(folder=folder, case=case, field=field, D=p.D, eps_dot=p.eps_dot, Lbox=L,
                eps=p.D / L**2, lD=lD, n_frames=int(len(F)), window=list(window),
                centres=[float(c) for c in CENTRES], bands=bands, acf_rings=rings)


def parse_run(text):
    folder, _, case = text.rpartition(":")
    if not folder:
        raise SystemExit(f"run {text!r}: expected SWEEP_DIR:CASE")
    return folder, int(case)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=parse_run)
    ap.add_argument("--field", default="stretch")
    ap.add_argument("--window", default="0.5:1", help="fraction of the run, as in structure_kr")
    ap.add_argument("--out", default="tilt_stretch.json")
    args = ap.parse_args(argv)
    out = {}
    for folder, case in args.runs:
        r = analyse(folder, case, args.field, parse_window(args.window))
        key = f"{folder.rstrip('/').split('/')[-1]}:{case}"
        out[key] = r
        print(f"## {key}  eps = {r['eps']:.3g} (D {r['D']:g}, Lbox {r['Lbox']:g}), l_D = {r['lD']:.4g}, {r['n_frames']} frames")
        for b in r["bands"]:
            print(f"   |k| l_D {b['lo']:g}-{b['hi']:g}: tilt peak {b['peak']}, variance fraction {b['frac']:.2f}")
        for g in r["acf_rings"]:
            print(f"   acf ring r = {g['r_over_lD']:.0f} l_D: tilt {g['tilt']:.1f}, max C {g['C']:.3f}")
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
