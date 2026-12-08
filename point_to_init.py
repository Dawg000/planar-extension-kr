"""Turn a continuation point into a starting field for sweep_kr.py --init-from.

    python point_to_init.py --from newton_edge_215_0025 --branch cont_Wi2.15_edge_down \
        --point 30 --out init_Wi215_p30

writes init_Wi215_p30/fields/case_0000.npz (one frame, at the start of a KR period) and
prints the tau_R to run it at. Then:

    python sweep_kr.py ... --set tau_R=<printed> --init-from init_Wi215_p30:0
"""
import argparse
import dataclasses
import os

import numpy as np

from continue_kr import load_newton
from kr_solver import KRSolver


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", required=True, help="the newton_kr.py folder the branch started from")
    ap.add_argument("--branch", required=True, help="continue_kr.py output folder")
    ap.add_argument("--point", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    _, p0, steps, _, _ = load_newton(args.src)
    d = np.load(os.path.join(args.branch, "points", f"point_{args.point:03d}.npz"))
    C, lam = d["C"], float(d["lam"])
    p = dataclasses.replace(p0, tau_R=1.0 / (3.0 * lam))
    s = KRSolver(p, steps)
    mean = C.mean(axis=(1, 2))
    os.makedirs(os.path.join(args.out, "fields"), exist_ok=True)
    np.savez_compressed(
        os.path.join(args.out, "fields", "case_0000.npz"),
        dC=(C - mean[:, None, None])[None].astype(np.float32),
        lattice=np.array([s.lattice()]),
        t=np.array([0.0]),
        mean=mean[None],
        eps_dot=p.eps_dot,
        G=p.G,
    )
    rms = float(np.sqrt(np.mean((C - mean[:, None, None]) ** 2)))
    print(f"{args.out}: point {args.point}, Z = {lam:.6g}, tau_R = {p.tau_R:.8g}, "
          f"eps_dot = {p.eps_dot:g}, steps_per_period = {steps}, rms over the 4 components = {rms:.5g}")


if __name__ == "__main__":
    main()
