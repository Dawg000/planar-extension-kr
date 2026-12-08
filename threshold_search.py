"""Adaptive search for the threshold amplitude of the initial noise: bisection in log(amp)
for each combination of the swept parameters, instead of running a full amp grid.

  python threshold_search.py --model rolie_poly --set eps_dot=10 ... \\
      --sweep tau_R=4.71e-4:2.66e-3:6:log --amp-range 1e-9 0.1 --tol 1.2 \\
      --seeds 0 1 --workers W --out z_tauR_search [--per-round 1] [--strain 12 ...]

Each search (one combination of the --sweep values, one seed; with --zip, the lists are
paired element by element instead, e.g. eps_dot and tau_R along a line of fixed Wi_R)
first runs the two ends of
--amp-range. If the smallest amp grows, or the largest decays, the threshold lies outside
the range and the search stops there. Otherwise it repeatedly runs --per-round amps evenly
spaced in log(amp) inside the current bracket (largest decayed amp, smallest grown amp)
and keeps the part where the outcome flips, until hi / lo <= --tol. All live searches
advance together in rounds: a round's cases run on --workers processes, then the brackets
are updated. More searches than workers, or --per-round > 1, keeps the workers busy.

Cases per search: 2 + per_round * ceil(log(log(hi/lo) / log(tol)) / log(per_round + 1)),
e.g. 2 + 7 = 9 for amp 1e-9 to 0.1 and tol 1.2 with --per-round 1 (a x2.15 grid over the
same range is 19 cases and brackets only to x2.15).

A case counts as grown, decayed or undecided by the test amp_threshold.py uses
(rms_final / rms_initial against --grow and --decay). An undecided case, or one that blew
up, errored or exceeded L_max, or that started above the --saturation stop level
('start_saturated': lower the top of --amp-range), ends its search (listed as such) instead
of steering it;
its bracket so far is still reported. Close to the threshold the outcome takes longer to
show, so if many searches end 'undecided', raise --strain (or loosen --tol).
Bisection assumes one switch per search: if the outcome is not monotone in amp, it finds
one switch only (and reports 'nonmonotone' if a run shows it).

Defaults differ from sweep_kr.py in two places, to save time on cases whose outcome is
already clear: --saturation 0.05 (stop once the rms passes 5% of |C_base|, well above the
transient peaks of decaying cases near threshold) and --decay-stop 0.01 (stop once the rms
falls below 1% of its initial value). Check that they suit a new parameter range.

Outputs per seed, in OUT_s{SEED}/: results.csv, series/ and config.json in sweep_kr.py's
format (the amps actually run are listed as the amp sweep), so amp_threshold.py and
viz_sweep.py work on them unchanged, plus search.csv with each search's final bracket.
Case numbers are in run order, not sweep_kr's product order, so pass rerun_case.py the
parameters by hand rather than --case. An existing output folder is not overwritten.
"""

import argparse
import csv
import itertools
import json
import math
import os
from multiprocessing import Pool

import numpy as np

from kr_solver import MODELS
from sweep_kr import (
    CONFIG_KEYS,
    RESULT_COLUMNS,
    SWEEP_DEFAULTS,
    cast,
    parse_sweep,
    run_case_safe,
)

FAILED = ("error", "blew_up", "exceeded_L_max")


def run(job):
    """run_case_safe, tagged with the seed so results can be routed to their folder."""
    seed, inner = job
    row, ts = run_case_safe(inner)
    return seed, row, ts


def classify(row, grow, decay):
    st = row["status"]
    if st.startswith(FAILED) or st == "no_steady_state":
        return st
    ratio = row["rms_final"] / row["rms_initial"]
    if st.startswith("unstable_saturated") and ratio <= grow:
        return "start_saturated"  # began above the --saturation level: no outcome
    return "grew" if ratio > grow else "decayed" if ratio < decay else "undecided"


def next_amps(sr, lo0, hi0, tol, per_round):
    """Amps to run next for a search, or [] after setting sr['kind'] when it is done."""
    if not sr["cases"]:
        return [lo0, hi0]
    bad = [o for _, o in sr["cases"] if o not in ("grew", "decayed")]
    if bad:
        sr["kind"] = bad[0]
        return []
    grew = sorted(a for a, o in sr["cases"] if o == "grew")
    dec = sorted(a for a, o in sr["cases"] if o == "decayed")
    if not grew:
        sr["kind"] = "above"
        return []
    hi = grew[0]
    lo = [a for a in dec if a < hi]
    if any(a > hi for a in dec):
        sr["kind"] = "nonmonotone"
        return []
    if not lo:
        sr["kind"] = "below"
        return []
    if hi / lo[-1] <= tol:
        sr["kind"] = "bracket"
        return []
    return [float(a) for a in np.geomspace(lo[-1], hi, per_round + 2)[1:-1]]


def bracket_of(sr):
    grew = sorted(a for a, o in sr["cases"] if o == "grew")
    dec = sorted(a for a, o in sr["cases"] if o == "decayed")
    hi = grew[0] if grew else math.nan
    lo = max((a for a in dec if not grew or a < hi), default=math.nan)
    return lo, hi


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--sweep", action="append", default=[], metavar="NAME=SPEC")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--amp-range", type=float, nargs=2, required=True, metavar=("LO", "HI"))
    ap.add_argument("--tol", type=float, default=1.2, help="stop when hi / lo <= tol")
    ap.add_argument("--per-round", type=int, default=1, help="amps per search per round")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument(
        "--zip",
        action="store_true",
        help="pair the --sweep lists element by element (all the same length) instead of "
        "taking every combination, e.g. eps_dot and tau_R at a fixed Wi_R",
    )
    ap.add_argument("--grow", type=float, default=2.0)
    ap.add_argument("--decay", type=float, default=0.5)
    # run options, as in sweep_kr.py (two defaults differ, see above)
    ap.add_argument("--strain", type=float, default=10.0)
    ap.add_argument("--steps-per-period", type=int, default=200)
    ap.add_argument("--dt-frac", type=float, default=0.1)
    ap.add_argument("--stiff-cfl", type=float, default=1.0)
    ap.add_argument("--max-cfl", type=float, default=1.0)
    ap.add_argument("--samples-per-period", type=int, default=20)
    ap.add_argument("--nmax", type=int, default=4)
    ap.add_argument("--noise-length", choices=("modes", "extension", "relaxation"), default="modes")
    ap.add_argument("--noise-space", choices=("state", "C"), default=None,
                    help="add the initial noise to the state (default) or to C (see sweep_kr.py)")
    ap.add_argument("--forcing-length", choices=("modes", "extension", "relaxation"), default="modes")
    ap.add_argument("--init-mode", default=None, metavar="optimal|pair|N1,N2[;M1,M2]",
                    help="start from optimal lattice modes instead of noise (see sweep_kr.py)")
    ap.add_argument("--sigma-tol", type=float, default=0.01)
    ap.add_argument("--saturation", type=float, default=0.05)
    ap.add_argument("--decay-stop", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    lo0, hi0 = sorted(args.amp_range)
    if not (0 < lo0 < hi0) or args.tol <= 1 or args.per_round < 1:
        raise SystemExit("need 0 < amp-range LO < HI, --tol > 1 and --per-round >= 1")
    fixed = dict(SWEEP_DEFAULTS)
    for item in args.set:
        name, _, value = item.partition("=")
        fixed[name] = cast(name, value)
    sweeps = dict(parse_sweep(spec) for spec in args.sweep)
    if "amp" in sweeps or "amp" in fixed:
        raise SystemExit("amp is searched over --amp-range; do not sweep or set it")
    if "eps_dot" not in sweeps and "eps_dot" not in fixed:
        raise SystemExit("set or sweep eps_dot")
    names = list(sweeps)
    if args.zip:
        if len({len(v) for v in sweeps.values()}) > 1:
            raise SystemExit("--zip: every --sweep list needs the same number of values")
        combos = list(zip(*sweeps.values())) or [()]
    else:
        combos = list(itertools.product(*sweeps.values())) or [()]
    outs = {s: f"{args.out}_s{s}" for s in args.seeds}
    for d in outs.values():
        if os.path.exists(d):
            raise SystemExit(f"{d} exists: choose a new --out")

    cfgs = {}
    for s in args.seeds:
        cfg = {k: getattr(args, k, None) for k in CONFIG_KEYS}
        cfg.update(amp=None, seed=s, save_fields=False, fields_per_period=10,
                   out=outs[s], schedule=None, remaps_per_stage=None)
        cfgs[s] = cfg
    columns = ["case", "model", *names, "amp",
               *[k for k in fixed if k not in names], *RESULT_COLUMNS]
    files, writers = {}, {}
    amps_run = {s: set() for s in args.seeds}
    n_case = {s: 0 for s in args.seeds}
    for s, d in outs.items():
        os.makedirs(os.path.join(d, "series"))
        files[s] = open(os.path.join(d, "results.csv"), "w", newline="")
        writers[s] = csv.DictWriter(files[s], columns, extrasaction="ignore")
        writers[s].writeheader()

    def write_config(s):
        cfg = {
            "model": args.model,
            "fixed": fixed,
            "sweeps": {**sweeps, "amp": sorted(amps_run[s])},
            **cfgs[s],
            "search": dict(amp_range=[lo0, hi0], tol=args.tol, per_round=args.per_round,
                           grow=args.grow, decay=args.decay, zip=args.zip),
        }
        with open(os.path.join(outs[s], "config.json"), "w") as f:
            json.dump(json.loads(json.dumps(cfg)), f, indent=2)

    # one search per (seed, combo); its finished cases as (amp, outcome)
    searches = [dict(seed=s, combo=c, cases=[], kind=None) for s in args.seeds for c in combos]
    with Pool(args.workers) as pool:
        for rnd in itertools.count():
            jobs, owner = [], {}
            for sr in searches:
                if sr["kind"] is not None:
                    continue
                for a in next_amps(sr, lo0, hi0, args.tol, args.per_round):
                    s = sr["seed"]
                    pdict = dict(fixed, model=args.model, **dict(zip(names, sr["combo"])), amp=a)
                    jobs.append((s, (n_case[s], pdict, cfgs[s])))
                    owner[(s, n_case[s])] = sr
                    n_case[s] += 1
                    amps_run[s].add(a)
            if not jobs:
                break
            live = sum(sr["kind"] is None for sr in searches)
            print(f"round {rnd}: {len(jobs)} cases for {live} searches", flush=True)
            for s in args.seeds:
                write_config(s)
            for s, row, ts in pool.imap_unordered(run, jobs):
                writers[s].writerow(row)
                files[s].flush()
                if ts is not None:
                    np.savez_compressed(
                        os.path.join(outs[s], "series", f"case_{row['case']:04d}.npz"), **ts
                    )
                sr = owner[(s, row["case"])]
                sr["cases"].append((row["amp"], classify(row, args.grow, args.decay)))
                swept = ", ".join(f"{n}={row[n]:.4g}" for n in names)
                print(f"  seed {s} {swept} amp={row['amp']:.3g}: {sr['cases'][-1][1]} "
                      f"({row['status']})", flush=True)
    for f in files.values():
        f.close()

    print(f"\n{'seed':>4} {'params':<30} {'kind':<14} {'amp_lo':>9} {'amp_hi':>9} cases")
    for s in args.seeds:
        with open(os.path.join(outs[s], "search.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([*names, "kind", "amp_lo", "amp_hi", "amp_c", "n_cases"])
            for sr in (x for x in searches if x["seed"] == s):
                lo, hi = bracket_of(sr)
                amp_c = math.sqrt(lo * hi) if sr["kind"] == "bracket" else math.nan
                w.writerow([*sr["combo"], sr["kind"], lo, hi, amp_c, len(sr["cases"])])
                params = ", ".join(f"{n}={v:.4g}" for n, v in zip(names, sr["combo"]))
                print(f"{s:>4} {params:<30} {sr['kind']:<14} {lo:9.3g} {hi:9.3g} {len(sr['cases']):>5}")
    if any(sr["kind"] == "start_saturated" for sr in searches):
        print("\nsome cases started above the --saturation stop level (rms(0) > saturation * "
              "|C_base|), so they say nothing about the threshold: lower --amp-range HI or "
              "raise --saturation")
    print(f"\n{sum(n_case.values())} cases in all; results in "
          + ", ".join(outs.values()) + " (search.csv in each)")


if __name__ == "__main__":
    main()
