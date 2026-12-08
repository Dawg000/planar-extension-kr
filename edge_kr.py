"""Edge tracking: follow the boundary between decaying and growing flows (the "edge" of
the subcritical instability) and find the state that sits on it.

  python edge_kr.py --model rolie_poly --set NAME=VALUE ... --amp-range LO HI \\
      [--init-from FOLDER:CASE[:FRAME] | --noise-length relaxation --seed 0] \\
      --strain 30 --workers 8 --out edge_464

  Continuing an edge state to new parameters (see branch_kr.py):
  python edge_kr.py ... --set tau_R=0.004 --init-from edge_464:0 --amp-guess 1 --out edge_next

How it works (bisection edge tracking, Itano & Toh 2001; Skufca, Yorke & Eckhardt 2006):
  1. Perturbation shape u: the initial noise of a sweep (peak amplitude 1, same --seed and
     --noise-length options, so the amplitude scale is that of sweep_kr --amp and
     threshold_search.py), or C - <C> of a saved field (--init-from, scaled so its peak is
     1). State X(a) = homogeneous steady state + a u. LO must decay and HI must grow (both
     are checked first; take them from a threshold search bracket). Without a bracket,
     --amp-guess A classifies the ladder A x F^k, k = -K..K (F = --bracket-factor,
     K = --bracket-steps) in one parallel round, shifting the ladder up or down if every
     rung decays or every rung grows (at most --bracket-rounds rounds), and takes the
     neighbouring decayed and grown rungs. With --init-from an edge state of nearby
     parameters, A = 1 is that state's own size.
  2. Refine: states on the segment X_lo + s (X_hi - X_lo), s in (0, 1), are classified in
     parallel (--workers of them per round, so the bracket shrinks by workers + 1 per
     round) until the two ends differ by less than --tol relative to the size of the
     fluctuation. Classification: run the state until rms(C - <C>) passes --grow-level x
     |C_base| (grew) or falls below --decay-frac x its own running peak (decayed), for at
     most --max-strain (undecided). The grow level must sit well above the edge state and
     below the saturated state: near the end of the structured branch the edge state grows
     towards it (rms 0.1-0.2 at Z = 50), so raise --grow-level there (0.1 gives about 0.35).
     If the followed trajectory collapses to the homogeneous state, the run stops with that
     message.
  3. Evolve the bracketing pair together. Their distance grows at the rate of the edge's
     unstable direction; once it exceeds --sep (relative), go back to step 2 from the
     current pair. Steps 2-3 repeat until --strain of edge trajectory has been followed.

The trajectory followed (the lower end of the bracket, within --tol of the edge) approaches
the edge state: an unstable state, steady, periodic or chaotic, whose stable manifold
separates decay from growth. Its amplitude and structure are the minimal "barrier" the
flow has to be pushed over, and the growth rate of the pair's separation is its unstable
growth rate.

Outputs in --out, in sweep_kr.py format so the other tools work on it (case 0):
  results.csv, config.json, series/case_0000.npz (rms, vrms, dtxx of the edge trajectory),
  fields/case_0000.npz (--fields-per-period snapshots), and
  edge.csv: one row per refinement (strain, bracket, relative bracket width, edge rms,
  separation growth rate per unit strain, classifications used, wall time). The first row
  also gives the bracketed amplitude a_c on the initial shape (a sharper version of a
  threshold search, at --tol).
  checkpoint.npz: the current pair and history; --resume continues from it.

Cost: every classification is a run of up to --max-strain; at N = 128 one round of
--workers parallel classifications can take minutes. Try N = 64 first.
"""

import argparse
import copy
import csv
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np

from kr_solver import KRSolver
from sweep_kr import (
    SWEEP_DEFAULTS,
    cast,
    case_params,
    fluctuation_rms,
    load_init,
    noise_length,
    plan_steps,
    save_frames,
    snapshot,
    steady_state,
    velocity_rms,
)


def make_solver(p, steps, state):
    s = KRSolver(p, steps)
    s.Ch = state["Ch"].copy()
    s.t, s.tau, s._step_in_period = state["t"], state["tau"], state["k"]
    return s


def state_of(s):
    return dict(Ch=s.Ch.copy(), t=s.t, tau=s.tau, k=s._step_in_period)


def fluct_norm(Ch):
    """rms of the (xx, xy, yy) fluctuation of a spectral state (state units)."""
    F = Ch[:3].copy()
    F[:, 0, 0] = 0
    return math.sqrt(np.sum(np.abs(F) ** 2)) / Ch.shape[-1] ** 2


def rel_dist(lo, hi):
    return fluct_norm(hi["Ch"] - lo["Ch"]) / max(fluct_norm(0.5 * (hi["Ch"] + lo["Ch"])), 1e-300)


def mix(lo, hi, s):
    out = dict(lo, Ch=lo["Ch"] + s * (hi["Ch"] - lo["Ch"]))
    if "a" in lo and "a" in hi:  # still on the initial line: carry the amplitude along
        out["a"] = lo["a"] + s * (hi["a"] - lo["a"])
    return out


def classify(job):
    """'grew', 'decayed' or 'undecided' for one state."""
    p, steps, state, grow, decay_frac, max_steps, every = job
    s = make_solver(p, steps, state)
    peak = fluctuation_rms(s)
    for k in range(1, max_steps + 1):
        s.step()
        if k % every:
            continue
        r = fluctuation_rms(s)
        if not np.isfinite(r) or r > grow:
            return "grew"
        peak = max(peak, r)
        if r < decay_frac * peak:
            return "decayed"
    return "undecided"


def refine(lo, hi, cls, pool, workers, tol, log):
    """Shrink the bracket (lo decays, hi grows) on the segment between them below tol."""
    n_cls = 0
    while rel_dist(lo, hi) > tol:
        ss = np.arange(1, workers + 1) / (workers + 1)
        out = pool.map(classify, [cls(mix(lo, hi, x)) for x in ss])
        n_cls += len(ss)
        grew = [x for x, o in zip(ss, out) if o == "grew"]
        dec = [x for x, o in zip(ss, out) if o == "decayed"]
        a = max([x for x in dec if not grew or x < min(grew)], default=0.0)
        b = min([x for x in grew if x > a], default=1.0)
        if a == 0.0 and b == 1.0:
            raise SystemExit("every state in the bracket was undecided: raise --max-strain")
        if any(o == "undecided" for o in out):
            log("  note: undecided classifications in this round (raise --max-strain if frequent)")
        lo, hi = mix(lo, hi, a), mix(lo, hi, b)
    return lo, hi, n_cls


def _classify_all(amps, at, cls, workers):
    with Pool(min(len(amps), workers)) as pool:
        return pool.map(classify, [cls(at(a)) for a in amps])


def ladder_bracket(amps, outcomes):
    """(largest decayed amp, smallest grown amp above it) on an increasing ladder, or None."""
    grew = [a for a, o in zip(amps, outcomes) if o == "grew"]
    dec = [a for a, o in zip(amps, outcomes) if o == "decayed" and (not grew or a < min(grew))]
    if not dec or not grew:
        return None
    return max(dec), min(a for a in grew if a > max(dec))


def find_bracket(guess, factor, steps, rounds, classify_amps, log):
    """Bracket the edge on the line a * u from a geometric ladder around guess. Every rung
    classified so far counts, so a bracket that falls between two shifted ladders is found."""
    seen = {}
    for r in range(rounds):
        amps = [guess * factor**k for k in range(-steps, steps + 1)]
        out = classify_amps(amps)
        log(f"bracket ladder {r}: " + ", ".join(f"{a:.3g} {o}" for a, o in zip(amps, out)))
        seen.update(zip(amps, out))
        b = ladder_bracket(sorted(seen), [seen[a] for a in sorted(seen)])
        if b:
            log(f"bracket: amp {b[0]:.4g} decays, {b[1]:.4g} grows")
            return b
        if all(o == "decayed" for o in out):
            guess *= factor ** (2 * steps + 1)
        elif all(o == "grew" for o in out):
            guess /= factor ** (2 * steps + 1)
        else:
            raise SystemExit("ladder has no decayed rung below a grown one (undecided runs): "
                             "raise --max-strain or give --amp-range")
    raise SystemExit(f"no bracket after {rounds} ladders: give --amp-range")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    amp = ap.add_mutually_exclusive_group(required=True)
    amp.add_argument("--amp-range", type=float, nargs=2, metavar=("LO", "HI"))
    amp.add_argument("--amp-guess", type=float, metavar="A",
                     help="find the bracket from a ladder around A (1 = the --init-from state's own size)")
    ap.add_argument("--bracket-factor", type=float, default=2.0)
    ap.add_argument("--bracket-steps", type=int, default=3)
    ap.add_argument("--bracket-rounds", type=int, default=4)
    ap.add_argument("--init-from", default=None, metavar="FOLDER:CASE[:FRAME]",
                    help="perturbation shape from a saved field (default: the sweep's initial noise)")
    ap.add_argument("--noise-length", choices=("modes", "extension", "relaxation"), default="relaxation")
    ap.add_argument("--nmax", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strain", type=float, default=30.0, help="strain of edge trajectory to follow")
    ap.add_argument("--tol", type=float, default=1e-5, help="relative bracket width after refining")
    ap.add_argument("--sep", type=float, default=1e-2, help="relative separation that triggers a refinement")
    ap.add_argument("--grow-level", type=float, default=0.05, help="grew: rms > this x |C_base|")
    ap.add_argument("--decay-frac", type=float, default=0.05, help="decayed: rms < this x its running peak")
    ap.add_argument("--max-strain", type=float, default=40.0,
                    help="longest classification run (near the edge, runs hover before deciding)")
    ap.add_argument("--steps-per-period", type=int, default=1000)
    ap.add_argument("--dt-frac", type=float, default=0.1)
    ap.add_argument("--stiff-cfl", type=float, default=1.0)
    ap.add_argument("--samples-per-period", type=int, default=40)
    ap.add_argument("--fields-per-period", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    pdict = dict(SWEEP_DEFAULTS, model=args.model)
    for item in args.set:
        k, _, v = item.partition("=")
        pdict[k] = cast(k, v)
    p = case_params(pdict)
    C0 = steady_state(p)
    if C0 is None:
        raise SystemExit("no homogeneous steady state at these parameters")
    steps, _ = plan_steps(p, C0, vars(args))
    every = max(1, steps // args.samples_per_period)
    fpp = min(args.fields_per_period, steps)
    eps_p = KRSolver(p, steps).lat.eps_p
    grow = args.grow_level * float(np.linalg.norm(C0[:3]))
    max_steps = int(math.ceil(args.max_strain / eps_p)) * steps
    cls = lambda st: (p, steps, st, grow, args.decay_frac, max_steps, every)

    os.makedirs(os.path.join(args.out, "series"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "fields"), exist_ok=True)
    ck_path = os.path.join(args.out, "checkpoint.npz")
    log_path = os.path.join(args.out, "edge_log.txt")

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    if args.resume:
        ck = np.load(ck_path, allow_pickle=True)
        lo, hi = ck["lo"].item(), ck["hi"].item()
        hist, frames, rows = ck["hist"].item(), list(ck["frames"]), list(ck["rows"])
        log(f"resuming at strain {lo['t'] * p.eps_dot:.2f}, refinement {len(rows)}")
    else:
        if os.path.exists(os.path.join(args.out, "edge.csv")):
            raise SystemExit(f"{args.out} already has a run: use --resume or a new --out")
        s = KRSolver(p, steps)
        s.set_C(np.broadcast_to(C0[:, None, None], (4, p.N, p.N)).copy())
        base = state_of(s)
        if args.init_from:
            if p.log_conformation or p.L_max:
                raise SystemExit("--init-from shapes need log_conformation=false and L_max=0")
            dC = load_init(args.init_from)[0]
            if dC.shape[-1] != p.N:
                raise SystemExit(f"saved field is N = {dC.shape[-1]}, this run has N = {p.N}")
            u = np.fft.fft2(dC / np.abs(dC[:3]).max())
            u[:, ~s.keep] = 0
        else:
            s.perturb(1.0, nmax=args.nmax, seed=args.seed, smooth_length=noise_length(p, args.noise_length))
            u = s.Ch - base["Ch"]
        at = lambda a: dict(base, Ch=base["Ch"] + a * u, a=a)
        if args.amp_range:
            a_lo, a_hi = args.amp_range
            with Pool(min(2, args.workers)) as pool:
                o = pool.map(classify, [cls(at(a_lo)), cls(at(a_hi))])
            log(f"checking the bracket: amp {a_lo:g} -> {o[0]}, amp {a_hi:g} -> {o[1]}")
            if o != ["decayed", "grew"]:
                raise SystemExit("--amp-range must have LO decaying and HI growing")
        else:
            a_lo, a_hi = find_bracket(args.amp_guess, args.bracket_factor, args.bracket_steps,
                                      args.bracket_rounds, lambda amps: _classify_all(amps, at, cls, args.workers), log)
        lo, hi = at(a_lo), at(a_hi)
        hist = dict(t=[], rms=[], vrms=[], dtxx=[], sep=[])
        frames, rows = [], []
        fixed = {k: v for k, v in pdict.items() if k != "model"}
        json.dump(dict(model=args.model, fixed=fixed, sweeps={}, edge=vars(args), save_fields=True,
                       fields_per_period=args.fields_per_period,
                       sigma_tol=0.01),  # sweep_kr default; viz_sweep's history labels need it
                  open(os.path.join(args.out, "config.json"), "w"), indent=2)

    def save():
        np.savez(ck_path, lo=np.array(lo, dtype=object), hi=np.array(hi, dtype=object),
                 hist=np.array(hist, dtype=object), frames=np.array(frames, dtype=object),
                 rows=np.array(rows, dtype=object))
        with open(os.path.join(args.out, "edge.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        if hist["t"]:
            np.savez_compressed(os.path.join(args.out, "series", "case_0000.npz"),
                                **{k: np.array(v) for k, v in hist.items()})
        if frames:
            save_frames(os.path.join(args.out, "fields", "case_0000.npz"), frames, p)
        r = dict(case=0, **pdict, amp=rows[0].get("amp_c", np.nan), status="edge",
                 sigma=np.nan, sigma_lam=np.nan, sigma_v_lam=np.nan, rms_initial=hist["rms"][0] if hist["rms"] else np.nan,
                 rms_final=hist["rms"][-1] if hist["rms"] else np.nan)
        with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, list(r))
            w.writeheader()
            w.writerow(r)

    with Pool(args.workers) as pool:
        while lo["t"] * p.eps_dot < args.strain:
            t0 = time.time()
            first = not rows
            lo, hi, n = refine(lo, hi, cls, pool, args.workers, args.tol, log)
            row = dict(refinement=len(rows), strain=lo["t"] * p.eps_dot, rel_width=rel_dist(lo, hi), classifications=n)
            if first:  # the bracket is still on the initial line: report it as an amplitude
                row.update(amp_lo=lo["a"], amp_hi=hi["a"], amp_c=math.sqrt(lo["a"] * hi["a"]))
                log(f"amplitude on the initial shape: {lo['a']:.6g} (decays) - {hi['a']:.6g} (grows)")
            sl, sh = make_solver(p, steps, lo), make_solver(p, steps, hi)
            ts, ds = [], []
            while True:
                sl.step()
                sh.step()
                if sl._step_in_period % max(1, steps // fpp) == 0:
                    frames.append(snapshot(sl))
                if sl._step_in_period % every:
                    continue
                d = rel_dist(state_of(sl), state_of(sh))
                snap = snapshot(sl)[0]
                hist["t"].append(sl.t)
                hist["rms"].append(fluctuation_rms(sl))
                hist["vrms"].append(velocity_rms(snap, sl.lattice(), p.G, p.eta_s, p.eps_dot))
                hist["dtxx"].append(float(np.abs(snap[0]).max()))
                hist["sep"].append(d)
                ts.append(sl.t * p.eps_dot)
                ds.append(d)
                collapsed = hist["rms"][-1] < 1e-3 * hist["rms"][0]
                if d > args.sep or sl.t * p.eps_dot >= args.strain or not np.isfinite(d) or collapsed:
                    break
            rate = np.polyfit(ts, np.log(ds), 1)[0] if len(ts) >= 3 else np.nan
            row.update(edge_rms=float(np.median(hist["rms"][-len(ts):])), sep_rate=float(rate),
                       strain_followed=ts[-1] - ts[0] if ts else 0.0, wall_s=round(time.time() - t0, 1))
            rows.append(row)
            lo, hi = state_of(sl), state_of(sh)
            log(f"refinement {row['refinement']}: strain {ts[-1]:.2f}, edge rms {row['edge_rms']:.3g}, "
                f"separation rate {rate:+.2f}/strain over {row['strain_followed']:.2f}, "
                f"{n} classifications, {row['wall_s']:.0f} s")
            save()
            if collapsed:
                raise SystemExit(
                    "edge trajectory collapsed to the homogeneous state (rms fell below 1e-3 of its start): "
                    "the 'grew' runs only crossed --grow-level transiently, so the bracket was not on the "
                    f"edge. Either the grow level ({grow:.3g} in rms) is below the edge state: raise "
                    "--grow-level towards the saturated state's rms and start a new --out; or there is no "
                    "saturated state to grow to here (past the end of the structured branch), in which "
                    "case no edge exists. Check with a saturated run at the same parameters")
    log(f"done: edge trajectory followed to strain {lo['t'] * p.eps_dot:.2f}")


if __name__ == "__main__":
    main()
