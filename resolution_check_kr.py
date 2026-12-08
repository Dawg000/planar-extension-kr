"""Resolution check of continuation points: does a fixed point at N stay one on a finer grid?

    python resolution_check_kr.py --from newton_edge_215_0025 --branch cont_Wi2.15_edge_down \
        --points 28,30 --factor 1.5 --eigs 40 --out rescheck_Wi215

For each point: the state is Fourier-interpolated onto N * factor points (exact for a band-
limited field) and the relative residual |Phi(x) - x| / |x - <x>| is computed on both grids.
A residual at the fine grid that stays small (well below the change in x along the branch
between neighbouring points) means the coarse solution is resolved and the branch, its folds
and its multipliers do not move. With --eigs M the multipliers are then recomputed on the
fine grid (M Arnoldi steps, central differences, translations projected out), to compare with
the coarse-grid values in the branch's points/eig_XXX_mM folders.

Writes OUT/summary.csv and, with --eigs, OUT/point_XXX/eigen.csv; log in OUT/log.txt.
"""
import argparse
import csv
import dataclasses
import os
import time
from types import SimpleNamespace

import numpy as np

from continue_kr import load_newton
from newton_kr import PeriodMap, fluct, fluct_rms, multipliers, norm


def upsample(C, f):
    """Exact Fourier interpolation of (4, N, N) periodic fields to round(N * f) points."""
    N = C.shape[-1]
    M = int(round(N * f))
    F = np.fft.fftshift(np.fft.fft2(C), axes=(-2, -1))
    pad = (M - N) // 2
    F = np.pad(F, [(0, 0)] + [(pad, M - N - pad)] * 2)
    return np.fft.ifft2(np.fft.ifftshift(F, axes=(-2, -1))).real * (M / N) ** 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", required=True, help="the newton_kr.py folder the branch started from")
    ap.add_argument("--branch", required=True, help="continue_kr.py output folder")
    ap.add_argument("--points", required=True, help="comma-separated point numbers")
    ap.add_argument("--factor", type=float, default=1.5, help="N_fine = N * factor (default 1.5: 128 -> 192)")
    ap.add_argument("--eigs", type=int, default=0, help="Arnoldi steps on the fine grid (0: residual only)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, "log.txt"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    _, p0, steps, _, _ = load_newton(args.src)
    rows = []
    for k in [int(v) for v in args.points.split(",")]:
        d = np.load(os.path.join(args.branch, "points", f"point_{k:03d}.npz"))
        x, lam = d["C"].astype(float), float(d["lam"])
        p = dataclasses.replace(p0, tau_R=1.0 / (3.0 * lam))
        t0 = time.time()
        m1 = PeriodMap(p, steps)
        r1 = norm(m1(x) - x) / norm(fluct(x))
        x2 = upsample(x, args.factor)
        p2 = dataclasses.replace(p, N=x2.shape[-1])
        m2 = PeriodMap(p2, steps)
        y2 = m2(x2)
        r2 = norm(y2 - x2) / norm(fluct(x2))
        row = dict(point=k, Z=lam, N=x.shape[-1], N_fine=x2.shape[-1], steps=steps,
                   steps_fine=m2.steps, rms=fluct_rms(x), rms_fine=fluct_rms(x2),
                   residual=r1, residual_fine=r2, seconds=round(time.time() - t0))
        log(f"point {k}: Z = {lam:.6g}, N {row['N']} -> {row['N_fine']}, residual {r1:.3g} -> {r2:.3g}, "
            f"rms {row['rms']:.6g} -> {row['rms_fine']:.6g} ({row['seconds']} s)")
        if args.eigs:
            sub = os.path.join(args.out, f"point_{k:03d}")
            os.makedirs(sub, exist_ok=True)
            ns = SimpleNamespace(eig_fd_eps=None, central=True, fd_eps=1e-7, deflate=True, eigs=args.eigs,
                                 eig_seed=0, out=sub)
            log(f"point {k}: {args.eigs} Arnoldi steps at N = {row['N_fine']}")
            multipliers(m2, x2, y2, ns, log)
        rows.append(row)
        with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
