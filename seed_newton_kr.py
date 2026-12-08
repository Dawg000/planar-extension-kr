"""Make a Newton first guess at a finer grid or in a larger box from a converged newton_kr state.

  python seed_newton_kr.py --state newton_Z50 --edge edge_Z50 --mode upsample --out seed_Z50_N256
  python seed_newton_kr.py --state newton_Z50 --edge edge_Z50 --mode tile     --out seed_Z50_box2
  python newton_kr.py --from seed_Z50_N256 --out newton_Z50_N256

--mode upsample  exact Fourier interpolation of the state onto a grid --factor times finer
                 (same box): a resolution check of the edge state.
--mode tile      --factor x --factor copies of the state in a box --factor times larger, at
                 the same N per original cell (N x factor) and the same D, so
                 eps = D / Lbox^2 drops by factor^2. The tiled state is an exact periodic state
                 of the larger box; Arnoldi then shows whether the larger box adds unstable
                 directions (e.g. subharmonics) that the single cell cannot hold.

Writes OUT/config.json (the --edge config with N, Lbox and steps per period changed) and
OUT/checkpoint.npz in edge_kr's format (lo = the state at a period boundary), which is all
newton_kr.py --from reads.
"""

import argparse
import json
import os

import numpy as np


def upsample(C, f):
    """Exact Fourier interpolation of (..., N, N) periodic fields to N * f points."""
    N = C.shape[-1]
    F = np.fft.fftshift(np.fft.fft2(C), axes=(-2, -1))
    pad = (N * f - N) // 2
    F = np.pad(F, [(0, 0)] * (C.ndim - 2) + [(pad, N * f - N - pad)] * 2)
    return np.fft.ifft2(np.fft.ifftshift(F, axes=(-2, -1))).real * f * f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True, help="newton_kr output folder (newton_state.npz)")
    ap.add_argument("--edge", required=True, help="the edge_kr folder that newton run started from")
    ap.add_argument("--mode", choices=("upsample", "tile"), required=True)
    ap.add_argument("--factor", type=int, default=2)
    ap.add_argument("--steps-per-period", type=int, help="override (default: keep, the solver raises it if needed)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    C = np.load(os.path.join(a.state, "newton_state.npz"))["C"].astype(float)
    cfg = json.load(open(os.path.join(a.edge, "config.json")))
    N = int(cfg["fixed"]["N"])
    if C.shape[-1] != N:
        raise SystemExit(f"state has N = {C.shape[-1]}, {a.edge} has N = {N}")
    if a.mode == "upsample":
        C2, change = upsample(C, a.factor), {"N": N * a.factor}
    else:
        L = float(cfg["fixed"].get("Lbox", 1.0))
        C2, change = np.tile(C, (1, a.factor, a.factor)), {"N": N * a.factor, "Lbox": L * a.factor}

    cfg["fixed"].update(change)
    sets = [s for s in cfg["edge"]["set"] if s.partition("=")[0] not in change]
    cfg["edge"]["set"] = sets + [f"{k}={v:g}" for k, v in change.items()]
    if a.steps_per_period:
        cfg["edge"]["steps_per_period"] = a.steps_per_period
    cfg["edge"]["out"] = a.out
    cfg["seed"] = dict(state=a.state, edge=a.edge, mode=a.mode, factor=a.factor)

    os.makedirs(a.out, exist_ok=True)
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    lo = dict(Ch=np.fft.fft2(C2), t=0.0, tau=0.0, k=0)
    np.savez(os.path.join(a.out, "checkpoint.npz"), lo=np.array(lo, dtype=object))
    d = C2 - C2.mean(axis=(-2, -1), keepdims=True)
    print(f"wrote {a.out}: {a.mode} x{a.factor}, N {N} -> {C2.shape[-1]}, {change}, "
          f"rms of C fluctuation {np.sqrt((d ** 2).mean()):.6g} (source {np.sqrt(((C - C.mean(axis=(-2, -1), keepdims=True)) ** 2).mean()):.6g})")


if __name__ == "__main__":
    main()
