"""Summarise dt_limit_sweep.sh.

Per job: status, steps per period actually run, peak advective CFL (max|v| k_max dt),
stiff number (largest linear rate x dt), mean saturated rms of C - <C> over strain > 5,
its change against the finest step count at the same (D, N), and cost per step.
Then: the fewest steps per period that ran clean at each N, and an extrapolation of the
constant-resolution path to N = 4096 (D ~ 1e-6), assuming steps per period grow as N
(advective CFL) and the cost of a step as N^2 log N (FFTs).

Usage: python dt_limit_summary.py [folder]   (default dtlim)
"""

import csv
import glob
import math
import os
import re
import sys

import numpy as np

EPS_P = 2 * math.log((1 + 5**0.5) / 2)  # Hencky strain per golden KR period
PERIODS = math.ceil(12 / EPS_P)  # periods per job at strain 12
SAT_STRAIN = 5.0  # saturated-state average taken over strain > this
FAILED = ("blew_up", "cfl_exceeded", "error", "no_steady_state")


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def load(root):
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "D*_N*_S*", "results.csv"))):
        folder = os.path.dirname(path)
        m = re.search(r"D([^_]+)_N(\d+)_S(\d+)$", folder)
        with open(path, newline="") as f:
            r = next(csv.DictReader(f), None)
        if r is None:
            continue
        D, N, S_req = float(m.group(1)), int(m.group(2)), int(m.group(3))
        S = (
            int(num(r.get("steps_per_period")) or S_req)
            if r.get("steps_per_period")
            else S_req
        )
        row = dict(
            D=D,
            N=N,
            S_req=S_req,
            S=S,
            status=r["status"],
            cfl=num(r.get("max_cfl")),
            stiff=num(r.get("stiff_rate_dt")),
            runtime=num(r.get("runtime_s")),
            rms_sat=float("nan"),
            ms_step=float("nan"),
            strain_end=float("nan"),
        )
        series = os.path.join(folder, "series", "case_0000.npz")
        if os.path.exists(series):
            d = np.load(series)
            strain = d["t"] * num(r["eps_dot"])
            row["strain_end"] = float(strain[-1])
            sat = strain > SAT_STRAIN
            if sat.sum() >= 3:
                row["rms_sat"] = float(d["rms"][sat].mean())
            steps_taken = strain[-1] / EPS_P * S
            if steps_taken > 0:
                row["ms_step"] = 1000 * row["runtime"] / steps_taken
        rows.append(row)
    return rows


def clean(r):
    return not r["status"].startswith(FAILED)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "dtlim"
    rows = load(root)
    if not rows:
        raise SystemExit(f"no finished jobs in {root}/")
    rows.sort(key=lambda r: (r["N"], r["S"]))

    print(
        f"{'D':>8} {'N':>5} {'steps':>6} {'status':<26} {'CFL':>5} {'stiff':>6} "
        f"{'strain':>6} {'rms_sat':>8} {'d_rms':>8} {'ms/step':>8} {'hours':>6}"
    )
    for N in sorted({r["N"] for r in rows}):
        group = [r for r in rows if r["N"] == N]
        ref = max(
            (r for r in group if clean(r) and np.isfinite(r["rms_sat"])),
            key=lambda r: r["S"],
            default=None,
        )
        for r in group:
            d = (
                (r["rms_sat"] / ref["rms_sat"] - 1)
                if ref and r is not ref
                else float("nan")
            )
            note = "" if r["S"] == r["S_req"] else f" (asked {r['S_req']})"
            print(
                f"{r['D']:8.3g} {r['N']:5d} {r['S']:6d} {r['status'][:26]:<26} "
                f"{r['cfl']:5.2f} {r['stiff']:6.2f} {r['strain_end']:6.1f} "
                f"{r['rms_sat']:8.4f} {d:+8.1e} {r['ms_step']:8.1f} "
                f"{r['runtime'] / 3600:6.2f}{note}"
            )

    # fewest clean steps per period at each N, and the cost of a run there
    best = {}
    for N in sorted({r["N"] for r in rows}):
        ok = [r for r in rows if r["N"] == N and clean(r) and np.isfinite(r["ms_step"])]
        if ok:
            best[N] = min(ok, key=lambda r: r["S"])
    if not best:
        return
    print("\nFewest steps per period that ran clean (check d_rms above for accuracy):")
    for N, r in best.items():
        print(
            f"  N {N:5d}: {r['S']:6d} steps/period, peak CFL {r['cfl']:.2f}, "
            f"{r['ms_step']:.1f} ms/step"
        )

    Nb = max(best)
    rb = best[Nb]
    cost = lambda N: rb["ms_step"] * (N / Nb) ** 2 * math.log2(N) / math.log2(Nb)
    print(
        f"\nExtrapolated from N = {Nb} (steps x N/{Nb}, ms/step x N^2 log N; one run of "
        f"{PERIODS} periods, strain 12, run alone at the measured per-step cost):"
    )
    D_b = rb["D"]
    for N in (1024, 2048, 4096):
        if N <= Nb:
            continue
        S = rb["S"] * N / Nb
        hours = cost(N) * S * PERIODS / 3.6e6
        print(
            f"  N {N:5d}, D {D_b * (Nb / N) ** 2:8.2g}: {S:7.0f} steps/period, "
            f"{cost(N):8.0f} ms/step, {hours:9.1f} h ({hours / 24:6.1f} days)"
        )


if __name__ == "__main__":
    main()
