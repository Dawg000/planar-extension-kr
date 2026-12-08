"""Turn a saved frame of a sweep run into a Newton first guess (a folder newton_kr.py --from reads).

  python frame_to_seed.py --fields dns_Wi215_above --case 3 --template edge_215_0025 --out seed_Wi215_Z15.5
  python newton_kr.py --from seed_Wi215_Z15.5 --out newton_Wi215_Z15.5

The frame (default: the last) must sit at the start of a KR period (sweep_kr.py --fields-per-period 1
saves exactly those). The template is any edge_kr folder with the same model settings: its config is
copied with tau_R and eps_dot replaced by the run's, as seed_newton_kr.py does for upsampled states.
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fields", required=True, help="sweep_kr output folder with fields/")
    ap.add_argument("--case", type=int, default=0)
    ap.add_argument("--frame", type=int, default=-1)
    ap.add_argument("--template", required=True, help="edge_kr folder whose config.json to copy")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = np.load(os.path.join(a.fields, "fields", f"case_{a.case:04d}.npz"))
    rows = {}
    import csv
    for r in csv.DictReader(open(os.path.join(a.fields, "results.csv"))):
        rows[int(r["case"])] = r
    row = rows[a.case]
    A = d["lattice"][a.frame]
    if not np.allclose(A, d["lattice"][0], atol=1e-9):
        raise SystemExit("this frame is not at the start of a KR period (its lattice differs from frame 0)")
    C = d["dC"][a.frame].astype(float) + d["mean"][a.frame].astype(float)[:, None, None]
    cfg = json.load(open(os.path.join(a.template, "config.json")))
    change = {"tau_R": float(row["tau_R"]), "eps_dot": float(row["eps_dot"])}
    cfg["fixed"].update(change)
    cfg["edge"]["set"] = [s for s in cfg["edge"]["set"] if s.partition("=")[0] not in change] + \
                         [f"{k}={v:.10g}" for k, v in change.items()]
    cfg["edge"]["out"] = a.out
    cfg["seed"] = dict(fields=a.fields, case=a.case, frame=a.frame, strain=float(d["t"][a.frame]) * change["eps_dot"])
    os.makedirs(a.out, exist_ok=True)
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    lo = dict(Ch=np.fft.fft2(C), t=0.0, tau=0.0, k=0)
    np.savez(os.path.join(a.out, "checkpoint.npz"), lo=np.array(lo, dtype=object))
    f = C - C.mean(axis=(-2, -1), keepdims=True)
    print(f"wrote {a.out}: {a.fields} case {a.case} frame {a.frame} (strain {cfg['seed']['strain']:.1f}), "
          f"tau_R {change['tau_R']:.8g} (Z {1 / (3 * change['tau_R']):.4g}), eps_dot {change['eps_dot']:g}, "
          f"rms of the xx, xy, yy fluctuation {np.sqrt(np.mean(f[:3] ** 2)):.5g}")


if __name__ == "__main__":
    main()
