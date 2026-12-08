"""Bifurcation diagram of the subcritical instability by continuation: follow the edge state
(lower, unstable branch) and the saturated state (upper branch) through a list of values of
one parameter, each run starting from the previous value's state.

  python branch_kr.py run --model rolie_poly --set log_conformation=false --set N=128 \\
      --set D=0.001 --set eta_s=0.001 --set beta=0.045 --set L_max=0 --set eps_dot=4.64 \\
      --param tau_R --values 0.004 0.003 0.0025 0.002 \\
      --edge-from edge_464:0 --sat-from viz_B_straddle_464:1 --workers 8 --out branch_464_down

  python branch_kr.py plot branch_464_down branch_464_up edge_464 --out branch_464.png

run: for each value v in order, two runs (either can be left out):
  edge      edge_kr.py --set PARAM=v --init-from <previous edge state> --amp-guess 1
            --strain EDGE_STRAIN: the previous edge state, put on the new homogeneous state,
            is scaled up and down until one copy decays and one grows, then tracked.
            Output OUT/edge_<PARAM><v>.
  saturated sweep_kr.py --set PARAM=v --init-from <previous saturated state> --amp 0
            --strain SAT_STRAIN --save-fields --saturation 100 (no early stop). Output OUT/sat_<PARAM><v>.
Each value's outputs become the next value's starting states, so give the values in order
moving away from the starting point. The time-step options (steps per period, dt_frac,
stiff_cfl, max_cfl) are taken from the run each state comes from; --edge-args/--sat-args
override them. The chain stops at a run that ended as cfl_exceeded, blew_up or error. Finished runs are skipped and an unfinished edge run
is resumed, so the same command restarts an interrupted continuation. Extra options go to
the runs with --edge-args "..." and --sat-args "...".

plot: collects every edge run (folder with edge.csv) and saturated run (other sweep folders,
case 0) under the given folders and plots, against Wi_R (or PARAM if Wi_R is fixed):
  (a) rms of the edge state (median over refinements past --settle strain) and of the
      saturated state (median over the second half of the run);
  (b) the edge state's unstable rate (separation rate of the bracketing pair) and the
      ratio edge rms / saturated rms. Where the two branches meet (ratio -> 1) is the fold
      beyond which no structured state exists; where the edge rms -> 0 is the subcritical
      onset of the homogeneous state's linear instability.
Writes OUT and OUT.csv.
"""

import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def tag(param, v):
    return f"{param}{v:g}"


def edge_done(d):
    log = os.path.join(d, "edge_log.txt")
    return os.path.exists(log) and "done:" in open(log).read()


NUMERICS = ("steps_per_period", "dt_frac", "stiff_cfl", "max_cfl")
BAD = ("cfl_exceeded", "blew_up", "exceeded_L_max", "error")


def numerics_of(spec, edge):
    """Time-step options of the run a state comes from, so the continuation keeps them
    (sweep_kr's defaults, 200 steps per period and max_cfl 1, are too coarse for saturated
    states). Edge runs keep theirs under config["edge"]; edge_kr has no max_cfl."""
    cfg = json.load(open(os.path.join(spec.split(":")[0], "config.json")))
    src = cfg.get("edge", cfg)
    keys = [k for k in NUMERICS if not (edge and k == "max_cfl")]
    return sum((["--" + k.replace("_", "-"), f"{src[k]:g}"] for k in keys if src.get(k) is not None), [])


def run_status(folder, case=0):
    """Status of a case in a finished run, or None if the run has no result for it yet."""
    import csv

    path = os.path.join(folder, "results.csv")
    if not os.path.exists(path):
        return None
    for row in csv.DictReader(open(path)):
        if int(row["case"]) == case:
            return str(row["status"])
    return None


def check_source(spec):
    """Refuse to continue from a run that is unfinished, has no saved state, or stopped on a
    failure."""
    folder, case = spec.split(":")[0], int(spec.split(":")[1])
    status = run_status(folder, case)
    if status is None:
        raise SystemExit(f"{spec} has no result yet (still running?): wait for it to finish")
    if status.startswith(BAD):
        raise SystemExit(f"{spec} ended as {status}: not a state to continue from")
    if not os.path.exists(os.path.join(folder, "fields", f"case_{case:04d}.npz")):
        raise SystemExit(f"{spec} has no saved fields (run it with --save-fields)")


def run(args):
    os.makedirs(args.out, exist_ok=True)
    sets = sum((["--set", s] for s in args.set), [])
    edge_prev, sat_prev = args.edge_from, args.sat_from
    for v in args.values:
        pv = ["--set", f"{args.param}={v:g}"]
        if edge_prev:
            check_source(edge_prev)
            d = os.path.join(args.out, "edge_" + tag(args.param, v))
            if edge_done(d):
                print(f"{d}: done, skipped")
            else:
                cmd = [sys.executable, os.path.join(HERE, "edge_kr.py"), "--model", args.model, *sets, *pv,
                       "--strain", f"{args.edge_strain:g}", "--workers", str(args.workers), "--out", d]
                if os.path.exists(os.path.join(d, "checkpoint.npz")):
                    cmd.append("--resume")
                else:
                    cmd += ["--init-from", edge_prev, "--amp-guess", "1", *numerics_of(edge_prev, True)]
                cmd += args.edge_args.split()
                print(" ".join(cmd), flush=True)
                if subprocess.call(cmd):
                    raise SystemExit(f"edge run at {args.param} = {v:g} failed; fix and rerun the same command")
            edge_prev = f"{d}:0"
        if sat_prev:
            check_source(sat_prev)
            d = os.path.join(args.out, "sat_" + tag(args.param, v))
            status = run_status(d)
            if status is not None and status.startswith(BAD):
                moved = d.rstrip("/") + ".failed"
                n = 1
                while os.path.exists(moved):
                    moved, n = f"{d.rstrip('/')}.failed{n}", n + 1
                os.rename(d, moved)  # keep the failed run for inspection; rerun this value
                print(f"{d} ended as {status}: moved to {moved} and running again")
                status = None
            if status is not None:
                print(f"{d}: done, skipped")
            else:
                cmd = [sys.executable, os.path.join(HERE, "sweep_kr.py"), "--model", args.model, *sets, *pv,
                       "--init-from", sat_prev, "--amp", "0", "--strain", f"{args.sat_strain:g}",
                       "--save-fields", "--saturation", "100", "--workers", "1", "--out", d,
                       *numerics_of(sat_prev, False)] + args.sat_args.split()
                print(" ".join(cmd), flush=True)
                if subprocess.call(cmd):
                    raise SystemExit(f"saturated run at {args.param} = {v:g} failed; fix and rerun")
            sat_prev = f"{d}:0"
            check_source(sat_prev)  # stop the chain here rather than build on a failed run
            z = np.load(os.path.join(d, "series", "case_0000.npz"))
            if z["rms"][-1] < 1e-3 * z["rms"].max():
                print(f"the structured state decayed at {args.param} = {v:g}: later values would start "
                      "from the homogeneous state, so the saturated branch stops here")
                sat_prev = None


def collect(folders):
    found = []
    for f in folders:
        cands = [f] if os.path.exists(os.path.join(f, "config.json")) else sorted(glob.glob(os.path.join(f, "*", "")))
        found += [c.rstrip("/") for c in cands if os.path.exists(os.path.join(c, "config.json"))
                  and ".failed" not in os.path.basename(c.rstrip("/"))]
    return found


def summarise(folder, settle):
    import csv

    cfg = json.load(open(os.path.join(folder, "config.json")))
    fx = cfg["fixed"]
    wd, wr = fx["eps_dot"] * fx.get("lam", 1.0), fx["eps_dot"] * fx["tau_R"]
    ser = np.load(os.path.join(folder, "series", "case_0000.npz"))
    t, rms = ser["t"] * fx["eps_dot"], ser["rms"]
    if os.path.exists(os.path.join(folder, "edge.csv")):
        rows = list(csv.DictReader(open(os.path.join(folder, "edge.csv"))))
        late = [r for r in rows if float(r["strain"]) >= settle] or rows[-1:]
        return dict(kind="edge", folder=folder, Wi_d=wd, Wi_R=wr, tau_R=fx["tau_R"], strain=float(t[-1]),
                    rms=float(np.median(rms[t >= settle])) if (t >= settle).any() else float(np.median(rms)),
                    rate=float(np.median([float(r["sep_rate"]) for r in late])),
                    amp_c=float(rows[0].get("amp_c") or "nan"))
    half = t >= 0.5 * t[-1]
    import pandas as pd

    status = pd.read_csv(os.path.join(folder, "results.csv")).status.iloc[0]
    # decayed: fell to under 1e-3 of its peak (the sweep's stable/unstable label comes from a
    # fitted rate and does not say this)
    return dict(kind="saturated", folder=folder, Wi_d=wd, Wi_R=wr, tau_R=fx["tau_R"], strain=float(t[-1]),
                rms=float(np.median(rms[half])), rate=np.nan, amp_c=np.nan, status=status,
                rms_end=float(rms[-1]), decayed=bool(rms[-1] < 1e-3 * rms.max()))


def plot(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    from viz_common import INK, INK2, MUTED, SERIES, SURFACE
    from viz_sweep import style_plot

    rows = [summarise(f, args.settle) for f in collect(args.folders)]
    if not rows:
        raise SystemExit("no runs found")
    df = pd.DataFrame(rows).sort_values(["kind", "Wi_R"])
    print(df.drop(columns=["folder"]).to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    e, s = df[df.kind == "edge"], df[df.kind == "saturated"]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    for a in (a0, a1):
        style_plot(a)
    a0.plot(e.Wi_R, e.rms, "o-", color=SERIES[0], lw=1.8, ms=6, label="edge state (unstable)")
    kept = s[~s.decayed.astype(bool)] if len(s) else s
    a0.plot(kept.Wi_R, kept.rms, "s-", color=SERIES[1], lw=1.8, ms=6, label="saturated state")
    if len(s) and s.decayed.astype(bool).any():
        d = s[s.decayed.astype(bool)]
        a0.plot(d.Wi_R, d.rms, "x", color=INK, ms=8, label="saturated run decayed (median of 2nd half)")
    a0.set_xscale("log")
    a0.set_yscale("log")
    a0.set_xlabel("Wi_R", color=INK2, fontsize=9)
    a0.set_ylabel("rms(C − ⟨C⟩)", color=INK2, fontsize=9)
    a0.set_title("(a) branches (homogeneous state: rms = 0)", loc="left", color=INK, fontsize=9)
    a0.legend(frameon=False, fontsize=8, labelcolor=INK2)
    a1.plot(e.Wi_R, e.rate, "o-", color=SERIES[0], lw=1.8, ms=6, label="edge unstable rate (per unit strain)")
    if len(s):
        m = pd.merge(e, kept, on="Wi_R", suffixes=("_e", "_s"))
        a1.plot(m.Wi_R, m.rms_e / m.rms_s, "^-", color=SERIES[2], lw=1.8, ms=6, label="edge rms / saturated rms")
    a1.axhline(1, color=MUTED, ls=":", lw=1)
    a1.set_xscale("log")
    a1.set_xlabel("Wi_R", color=INK2, fontsize=9)
    a1.set_title("(b) edge instability and distance between branches", loc="left", color=INK, fontsize=9)
    a1.legend(frameon=False, fontsize=8, labelcolor=INK2)
    wd = sorted(set(np.round(df.Wi_d, 3)))
    fig.suptitle(f"Wi_d = {', '.join(f'{w:g}' for w in wd)}", color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(args.out, facecolor=SURFACE)
    df.to_csv(os.path.splitext(args.out)[0] + ".csv", index=False)
    print(f"wrote {args.out} and {os.path.splitext(args.out)[0]}.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    r.add_argument("--param", required=True, help="the Params field to continue in, e.g. tau_R")
    r.add_argument("--values", type=float, nargs="+", required=True)
    r.add_argument("--edge-from", default=None, metavar="FOLDER:CASE", help="edge state to start from")
    r.add_argument("--sat-from", default=None, metavar="FOLDER:CASE", help="saturated state to start from")
    r.add_argument("--edge-strain", type=float, default=15.0)
    r.add_argument("--sat-strain", type=float, default=20.0)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--edge-args", default="")
    r.add_argument("--sat-args", default="")
    r.add_argument("--out", required=True)
    q = sub.add_parser("plot")
    q.add_argument("folders", nargs="+")
    q.add_argument("--settle", type=float, default=8.0, help="strain after which the edge state counts as settled")
    q.add_argument("--out", default="branch.png")
    args = ap.parse_args()
    if args.cmd == "run":
        if not (args.edge_from or args.sat_from):
            raise SystemExit("give --edge-from and/or --sat-from")
        run(args)
    else:
        plot(args)


if __name__ == "__main__":
    main()
