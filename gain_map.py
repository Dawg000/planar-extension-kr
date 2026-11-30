"""Map of the peak linear transient gain G_max over the (Wi_d, Wi_R) plane, and the threshold
amplitude it predicts, from one small-amplitude run per point.

Run a grid (one case per point, all at the same small amp):
  python gain_map.py run --model rolie_poly --set N=128 --set D=0.001 ... \\
      --wi-d 1.5:31.6:12:log --wi-r 0.01:0.1:11:log --amp 1e-10 --strain 3 \\
      --workers W --out gain_grid [--seed 0] [--resume] [--zip]
      [--save-fields --fields-per-period 10]

Plot (any folders with series: gain grids, or threshold sweeps / searches, from which the
smallest-amp case at each point is used):
  python gain_map.py plot gain_grid [more dirs] [--out gain_map.png] [--where N=128]
      [--fit 2.3 2.1] [--measured threshold_map.csv] [--max-edge 0.5]

run: the grid is the product of the --wi-d and --wi-r values (specs: a,b,c or lo:hi:n or
lo:hi:n:log; with --zip the two lists are paired element by element instead), with eps_dot = Wi_d / lam and tau_R = Wi_R / eps_dot. Points without a steady
state (Wi_R >= 0.5 for Rolie-Poly without finite extensibility) are skipped by sweep_kr.
amp must be small enough that the run stays linear (rms(0) * G_max << the saturated rms,
about 0.3 here): 1e-10 is safe for G_max up to ~1e8. The transient peaks within about one
strain unit in the runs so far, so --strain 3 is enough; a point whose rms is still rising
at the end is flagged (its G_max is a lower bound, and it may be linearly unstable). The
output folder is in sweep_kr.py format (results.csv, series/, config.json, and fields/ with
--save-fields, for viz_sweep.py movie). With --resume,
cases already in results.csv are skipped and the rest are appended.

plot: G_max = max over the run of rms(t) / rms(0). Points seen in several folders (seeds)
are pooled by geometric mean. Left panel: log10 G_max (darker = more amplification), with
contours; upward triangles mark runs still growing at the end, or grown from tiny noise
(rms(0) < 1e-6) all the way to the saturation stop, whose G_max is only a lower bound. The
.csv also gives the growth rate per unit strain over the last KR period of each run
(positive and steady at a linearly unstable point; this rate oscillates within a period, so
compare whole periods). Right panel: the predicted
threshold amp_c = A * G_max^(-B) from --fit A B (default 2.3 2.1, the fit to the bracketed
thresholds at N = 128, seed 0, relaxation-length noise), as contours, with measured
thresholds from a threshold_map.py .csv drawn as points on the same colour scale if
--measured is given (only meaningful for runs with the same N, D, noise and seed
statistics). Writes the points to a .csv next to --out, with the measured amp_c where a
measured point matches (same Wi_d and Wi_R to 3 significant figures). With --measured,
G_max is also interpolated (linearly in log coordinates) at every measured point inside
the grid, the measured and predicted thresholds are compared there and refitted, and the
comparison is written to OUT_measured.csv.
"""

import argparse
import csv
import dataclasses
import json
import math
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from kr_solver import MODELS, Params, kr_lattice
from sweep_kr import CONFIG_KEYS, RESULT_COLUMNS, SWEEP_DEFAULTS, cast, run_case_safe

DEFAULTS = {f.name: f.default for f in dataclasses.fields(Params)}
SKIP = ("error", "no_steady_state", "blew_up", "exceeded_L_max")


def grid(spec):
    """'a,b,c', 'lo:hi:n' or 'lo:hi:n:log' -> list of floats."""
    if ":" in spec:
        p = spec.split(":")
        lo, hi, n = float(p[0]), float(p[1]), int(p[2])
        return list(
            np.geomspace(lo, hi, n) if p[3:] == ["log"] else np.linspace(lo, hi, n)
        )
    return [float(v) for v in spec.split(",")]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


# --- run -------------------------------------------------------------------------------
def cmd_run(argv):
    ap = argparse.ArgumentParser(prog="gain_map.py run")
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--wi-d", required=True, help="Wi_d = eps_dot * lam values")
    ap.add_argument("--wi-r", required=True, help="Wi_R = eps_dot * tau_R values")
    ap.add_argument("--amp", type=float, default=1e-10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strain", type=float, default=3.0)
    ap.add_argument("--steps-per-period", type=int, default=1000)
    ap.add_argument("--dt-frac", type=float, default=0.1)
    ap.add_argument("--stiff-cfl", type=float, default=1.0)
    ap.add_argument("--max-cfl", type=float, default=1.5)
    ap.add_argument("--samples-per-period", type=int, default=40)
    ap.add_argument("--nmax", type=int, default=4)
    ap.add_argument(
        "--noise-length",
        choices=("modes", "extension", "relaxation"),
        default="relaxation",
    )
    ap.add_argument(
        "--noise-space",
        choices=("state", "C"),
        default=None,
        help="add the initial noise to the state (default) or to C (see sweep_kr.py)",
    )
    ap.add_argument(
        "--forcing-length",
        choices=("modes", "extension", "relaxation"),
        default="modes",
    )
    ap.add_argument("--saturation", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--zip",
        action="store_true",
        help="pair --wi-d and --wi-r element by element (same length) instead of a grid",
    )
    ap.add_argument(
        "--save-fields",
        action="store_true",
        help="save field snapshots to OUT/fields/ (for viz_sweep.py movie)",
    )
    ap.add_argument("--fields-per-period", type=int, default=10)
    args = ap.parse_args(argv)

    fixed = dict(SWEEP_DEFAULTS)
    for item in args.set:
        name, _, value = item.partition("=")
        fixed[name] = cast(name, value)
    for k in ("eps_dot", "tau_R", "amp"):
        if k in fixed:
            raise SystemExit(f"{k} is set by the grid; do not --set it")
    lam = float(fixed.get("lam", DEFAULTS["lam"]))
    if args.zip:
        wds, wrs = grid(args.wi_d), grid(args.wi_r)
        if len(wds) != len(wrs):
            raise SystemExit(
                f"--zip: --wi-d has {len(wds)} values, --wi-r has {len(wrs)}"
            )
        points = list(zip(wds, wrs))
    else:
        points = [(wd, wr) for wd in grid(args.wi_d) for wr in grid(args.wi_r)]
    pdicts = [
        dict(
            fixed,
            model=args.model,
            eps_dot=float(wd / lam),
            tau_R=float(wr * lam / wd),
            amp=args.amp,
        )
        for wd, wr in points
    ]

    cfg = {k: getattr(args, k, None) for k in CONFIG_KEYS}
    cfg.update(
        amp=args.amp,
        sigma_tol=0.01,
        save_fields=args.save_fields,
        fields_per_period=args.fields_per_period,
        out=args.out,
        schedule=None,
        remaps_per_stage=None,
        decay_stop=None,
    )
    columns = [
        "case",
        "model",
        "eps_dot",
        "tau_R",
        "amp",
        *[k for k in fixed if k not in ("eps_dot", "tau_R", "amp")],
        *RESULT_COLUMNS,
    ]
    results = os.path.join(args.out, "results.csv")
    done = set()
    if os.path.exists(args.out):
        if not args.resume:
            raise SystemExit(
                f"{args.out} exists: use --resume to continue it, or a new --out"
            )
        old = json.load(open(os.path.join(args.out, "config.json")))
        if old["gain_map"]["points"] != [list(p) for p in points] or old[
            "fixed"
        ] != json.loads(json.dumps(fixed)):
            raise SystemExit(
                "--resume: the grid or the --set values differ from the original run"
            )
        done = {
            int(r["case"])
            for r in csv.DictReader(open(results))
            if not r["status"].startswith("error")
        }
    else:
        os.makedirs(os.path.join(args.out, "series"))
        config = {
            "model": args.model,
            "fixed": fixed,
            "sweeps": {
                "eps_dot": [p["eps_dot"] for p in pdicts],
                "tau_R": [p["tau_R"] for p in pdicts],
                "amp": [args.amp],
            },
            **cfg,
            "gain_map": {"points": [list(p) for p in points], "lam": lam},
        }
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump(json.loads(json.dumps(config)), f, indent=2)
        with open(results, "w", newline="") as f:
            csv.DictWriter(f, columns).writeheader()
    if args.save_fields:
        os.makedirs(os.path.join(args.out, "fields"), exist_ok=True)

    jobs = [(i, p, cfg) for i, p in enumerate(pdicts) if i not in done]
    print(f"{len(points)} points, {len(jobs)} to run -> {results}", flush=True)
    with open(results, "a", newline="") as f, Pool(args.workers) as pool:
        w = csv.DictWriter(f, columns, extrasaction="ignore")
        for k, (row, ts) in enumerate(pool.imap_unordered(run_case_safe, jobs), 1):
            w.writerow(row)
            f.flush()
            if ts is not None:
                np.savez_compressed(
                    os.path.join(args.out, "series", f"case_{row['case']:04d}.npz"),
                    **ts,
                )
                g = float(np.max(ts["rms"]) / ts["rms"][0])
                note = f"G_max={g:.3g}"
            else:
                note = ""
            wd, wr = points[row["case"]]
            print(
                f"[{k}/{len(jobs)}] Wi_d={wd:.3g} Wi_R={wr:.3g}  {row['status']}  {note}",
                flush=True,
            )


# --- plot ------------------------------------------------------------------------------
def gain_of(path, eps_dot, eps_p):
    """(G_max, strain at the peak, still growing at the end, growth rate per unit strain over
    the last KR period) from a series file."""
    d = np.load(path)
    r = d["rms"] / d["rms"][0]
    s = d["t"] * eps_dot
    k = int(np.argmax(r))
    tail = s >= s[-1] - eps_p  # the last KR period
    rate = np.polyfit(s[tail], np.log(r[tail]), 1)[0] if tail.sum() >= 3 else 0.0
    growing = bool(k >= len(r) - 2 and rate > 0)
    return float(r.max()), float(s[k]), growing, float(rate)


def cmd_plot(argv):
    ap = argparse.ArgumentParser(prog="gain_map.py plot")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default="gain_map.png")
    ap.add_argument("--where", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument(
        "--fit", type=float, nargs=2, default=(2.3, 2.1), metavar=("A", "B")
    )
    ap.add_argument("--measured", help="threshold_map.py .csv to overlay")
    ap.add_argument("--max-edge", type=float, default=0.5)
    args = ap.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.tri import Triangulation

    from viz_common import INK, INK2, MUTED, SURFACE
    from viz_sweep import style_plot

    where = {}
    for item in args.where:
        k, _, v = item.partition("=")
        where[k] = num(v)

    # smallest-amp usable case at each (folder, point)
    picks, params = {}, []
    for d in args.dirs:
        cfg = json.load(open(os.path.join(d, "config.json")))
        for r in csv.DictReader(open(os.path.join(d, "results.csv"))):
            p = {**DEFAULTS, **cfg["fixed"], **{k: num(v) for k, v in r.items()}}
            if any(str(p.get(k)) != str(v) and p.get(k) != v for k, v in where.items()):
                continue
            if r["status"].startswith(SKIP):
                continue
            path = os.path.join(d, "series", f"case_{int(r['case']):04d}.npz")
            if not os.path.exists(path):
                continue
            wd = float(f"{p['eps_dot'] * p['lam']:.3g}")
            wr = float(f"{p['eps_dot'] * p['tau_R']:.3g}")
            key = (d, wd, wr)
            if key not in picks or p["amp"] < picks[key][0]["amp"]:
                picks[key] = (p, path)
            params.append(p)
    if not picks:
        raise SystemExit("no usable cases (check --where)")
    free = {"eps_dot", "tau_R", "amp", "model", "forcing_amp"}
    differ = {
        k: sorted({str(p.get(k)) for p in params})
        for k in (f.name for f in dataclasses.fields(Params))
        if k not in free
    }
    differ = {k: v for k, v in differ.items() if len(v) > 1}
    if differ:
        raise SystemExit(
            "cases differ in "
            + "; ".join(f"{k}: {', '.join(v)}" for k, v in differ.items())
            + " (select one value with --where NAME=VALUE)"
        )

    per_point = defaultdict(list)
    nonlinear = 0
    for (d, wd, wr), (p, path) in picks.items():
        G, s_pk, growing, rate = gain_of(
            path, p["eps_dot"], kr_lattice(p["kr_lattice"]).eps_p
        )
        if float(p["rms_final"]) > 1e-2:
            if float(p["rms_initial"]) < 1e-6 and str(p["status"]).startswith(
                "unstable_saturated"
            ):
                # grew from tiny noise all the way to the saturation stop: unbounded growth,
                # G_max is a lower bound (the run stops while still rising)
                per_point[(wd, wr)].append((G, s_pk, True, rate))
            else:
                nonlinear += 1  # started at nonlinear amplitude: not a linear gain
            continue
        per_point[(wd, wr)].append((G, s_pk, growing, rate))
    measured = {}
    if args.measured:
        for r in csv.DictReader(open(args.measured)):
            if r["kind"] == "bracket":
                measured[(float(r["Wi_d"]), float(r["Wi_R"]))] = float(r["amp_c"])
    A, B = args.fit
    pts = []
    for (wd, wr), gs in sorted(per_point.items()):
        lg = [math.log10(g[0]) for g in gs]
        G = 10 ** float(np.mean(lg))
        pts.append(
            dict(
                Wi_d=wd,
                Wi_R=wr,
                Z=wd / (3 * wr),
                G_max=G,
                seed_spread=10 ** (max(lg) - min(lg)) if len(lg) > 1 else math.nan,
                strain_peak=float(np.mean([g[1] for g in gs])),
                growing=any(g[2] for g in gs),
                rate_last_period=float(np.mean([g[3] for g in gs])),
                n=len(gs),
                amp_c_pred=A * G ** (-B),
                amp_c_measured=measured.get((wd, wr), math.nan),
            )
        )
    csv_path = os.path.splitext(args.out)[0] + ".csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, list(pts[0]))
        w.writeheader()
        w.writerows(pts)

    L = math.log10
    x = np.array([L(p["Wi_d"]) for p in pts])
    y = np.array([L(p["Wi_R"]) for p in pts])
    lgG = np.array([L(p["G_max"]) for p in pts])
    lpred = np.array([L(p["amp_c_pred"]) for p in pts])
    tri = Triangulation(x, y) if len(pts) >= 3 else None
    if tri is not None:
        e = np.array(
            [
                [
                    np.hypot(x[a] - x[b], y[a] - y[b])
                    for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))
                ]
                for t in tri.triangles
            ]
        )
        tri.set_mask(e.max(axis=1) > args.max_edge)
        if tri.mask.all():
            tri = None

    dark_low = LinearSegmentedColormap.from_list(
        "s", ["#0b2a52", "#174f96", "#2a78d6", "#6ea3e6", "#cfe0f5"]
    )
    dark_high = dark_low.reversed()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=150)
    fig.patch.set_facecolor(SURFACE)

    def ticks(ax):
        for axis, vals in (
            (ax.xaxis, [p["Wi_d"] for p in pts]),
            (ax.yaxis, [p["Wi_R"] for p in pts]),
        ):
            lo, hi = min(vals), max(vals)
            t = [
                m * 10.0**k
                for k in range(math.floor(L(lo)) - 1, math.ceil(L(hi)) + 1)
                for m in (1, 2, 5)
            ]
            t = [v for v in t if lo / 1.3 <= v <= hi * 1.3]
            axis.set_ticks([L(v) for v in t])
            axis.set_ticklabels([f"{v:g}" for v in t])
        ax.set_xlim(x.min() - 0.06, x.max() + 0.06)
        ax.set_ylim(y.min() - 0.06, y.max() + 0.06)
        ax.set_xlabel("Wi_d = ε̇ λ", color=INK2, fontsize=9)
        ax.set_ylabel("Wi_R = ε̇ τ_R", color=INK2, fontsize=9)

    def colorbar(sc, ax, label):
        cb = fig.colorbar(sc, ax=ax, pad=0.02)
        cb.set_label(label, color=INK2, fontsize=9)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=MUTED, labelsize=8)

    # (a) gain
    style_plot(a1)
    nG = Normalize(math.floor(lgG.min()), math.ceil(lgG.max()))
    if tri is not None:
        cs = a1.tricontour(
            tri,
            lgG,
            levels=np.arange(nG.vmin, nG.vmax + 0.5, 0.5),
            colors=MUTED,
            linewidths=0.8,
            linestyles="solid",
        )
        a1.clabel(cs, fmt=lambda v: f"10^{v:g}", fontsize=7, colors=INK2)
    sc = a1.scatter(
        x,
        y,
        c=lgG,
        cmap=dark_high,
        norm=nG,
        s=40,
        edgecolors=SURFACE,
        linewidths=1,
        zorder=3,
    )
    gr = [i for i, p in enumerate(pts) if p["growing"]]
    if gr:
        a1.scatter(
            x[gr],
            y[gr],
            marker="^",
            s=70,
            facecolors="none",
            edgecolors=INK,
            linewidths=1.3,
            zorder=4,
        )
    colorbar(sc, a1, "log₁₀ G_max")
    ticks(a1)
    a1.set_title("(a) peak linear transient gain", color=INK, fontsize=10, loc="left")
    if gr:
        a1.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    marker="^",
                    ls="",
                    mfc="none",
                    mec=INK,
                    label="still growing at the end (G is a lower bound)",
                )
            ],
            frameon=False,
            fontsize=7.5,
            labelcolor=INK2,
            loc="upper left",
        )

    # (b) predicted threshold, with measured points
    style_plot(a2)
    lm = np.array(
        [L(p["amp_c_measured"]) for p in pts if np.isfinite(p["amp_c_measured"])]
    )
    vals = np.concatenate([lpred, lm]) if lm.size else lpred
    nA = Normalize(math.floor(vals.min()), math.ceil(min(vals.max(), 0)))
    if tri is not None:
        cs = a2.tricontour(
            tri,
            lpred,
            levels=np.arange(nA.vmin, nA.vmax + 1),
            colors=MUTED,
            linewidths=0.9,
            linestyles="solid",
        )
        a2.clabel(cs, fmt=lambda v: f"10^{v:.0f}", fontsize=7, colors=INK2)
    handles = []
    if args.measured:
        mk = [(L(wd), L(wr), L(v)) for (wd, wr), v in measured.items()]
        if mk:
            mx, my, mv = map(np.array, zip(*mk))
            sc2 = a2.scatter(
                mx,
                my,
                c=mv,
                cmap=dark_low,
                norm=nA,
                s=46,
                edgecolors=SURFACE,
                linewidths=1.2,
                zorder=3,
            )
            colorbar(sc2, a2, "log₁₀ amp_c (measured points)")
            handles.append(
                Line2D(
                    [],
                    [],
                    marker="o",
                    ls="",
                    color="#2a78d6",
                    label="measured threshold",
                )
            )
    handles.append(
        Line2D([], [], color=MUTED, label=f"predicted: amp_c = {A:g} G_max^-{B:g}")
    )
    a2.legend(
        handles=handles, frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper left"
    )
    ticks(a2)
    a2.set_title(
        "(b) threshold predicted from G_max", color=INK, fontsize=10, loc="left"
    )

    p0 = picks[next(iter(picks))][0]
    fig.text(
        0.01,
        0.005,
        f"{p0['model']}, N = {p0['N']:g}, D = {p0['D']:g}; {len(pts)} points from {len(args.dirs)} folders "
        f"(smallest amp at each point; seeds pooled by geometric mean). G_max = max rms(t)/rms(0). "
        f"Contours on a triangulation in log coordinates.",
        fontsize=6.5,
        color=MUTED,
        wrap=True,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(args.out, facecolor=SURFACE)

    print(f"wrote {args.out} and {csv_path}: {len(pts)} points")
    if nonlinear:
        print(
            f"left out {nonlinear} points whose smallest amp already grew nonlinearly (rerun them at smaller amp)"
        )
    g = [p for p in pts if p["growing"]]
    if g:
        print(
            f"{len(g)} points still growing at the end, or grown from tiny noise to saturation "
            "(G_max is a lower bound; candidates for linear instability):"
        )
        for p in g:
            print(
                f"  Wi_d={p['Wi_d']:g}, Wi_R={p['Wi_R']:g}: G >= {p['G_max']:.3g}, "
                f"growth rate over the last KR period {p['rate_last_period']:+.2f} per unit strain"
            )
    if measured and tri is not None:
        # G_max interpolated (linearly in log coordinates) at each measured point inside the grid
        from matplotlib.tri import LinearTriInterpolator

        interp = LinearTriInterpolator(tri, lgG)
        rows = []
        for (wd, wr), v in sorted(measured.items()):
            lg = interp(L(wd), L(wr))
            if np.ma.is_masked(lg):
                continue
            G = 10 ** float(lg)
            rows.append(
                dict(
                    Wi_d=wd,
                    Wi_R=wr,
                    amp_c_measured=v,
                    G_max_interp=G,
                    amp_c_pred=A * G ** (-B),
                )
            )
        if rows:
            mpath = os.path.splitext(args.out)[0] + "_measured.csv"
            with open(mpath, "w", newline="") as f:
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            lm_ = np.log10([r["amp_c_measured"] for r in rows])
            lG_ = np.log10([r["G_max_interp"] for r in rows])
            res = lm_ - np.log10([r["amp_c_pred"] for r in rows])
            b, a = np.polyfit(lG_, lm_, 1)
            print(
                f"measured vs predicted at {len(rows)} measured points inside the grid "
                f"(G_max interpolated): median ratio {10 ** np.median(res):.2f}, scatter x{10 ** res.std():.1f} "
                f"-> {mpath}"
            )
            print(
                f"  refit on these points: amp_c = {10**a:.2g} G_max^{b:.2f} "
                f"(scatter x{10 ** (lm_ - np.polyval([b, a], lG_)).std():.1f}); pass it with --fit"
            )
        else:
            print("no measured point lies inside the gain grid")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("run", "plot"):
        raise SystemExit(__doc__)
    {"run": cmd_run, "plot": cmd_plot}[sys.argv[1]](sys.argv[2:])
