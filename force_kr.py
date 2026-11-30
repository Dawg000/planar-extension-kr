"""Continuous stochastic forcing: does sustained noise below the kick threshold tip the flow?

  python force_kr.py SWEEP_DIR [SWEEP_DIR ...] [--tip 0.1] [--out force.png]

Each SWEEP_DIR is a sweep over forcing_amp (--set forcing_amp / --sweep forcing_amp, with a
negligible initial kick). A case "tipped" if rms(C - <C>) reached --tip (default 0.1, a
third of the saturated level ~0.3) before the run ended; the tipping strain is where it
first did. Otherwise it sits at a noise floor: the median rms over the last 5 units of
strain, reported as floor/A (constant in A while the response is linear), together with
the drift of the floor (last 5 strain over strain 2-5; > 1 means still rising, so the case
may yet tip in a longer run). Per folder, the bracket for the tipping amplitude A_c (largest
A that did not tip, smallest that did) and its geometric mean are printed, with the floor
the largest non-tipping A reached.

Writes OUT (rms against strain, one panel per folder, coloured by A) and OUT.csv.
"""

import argparse
import csv
import os

import numpy as np

from viz_sweep import load_sweep


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--tip", type=float, default=0.1)
    ap.add_argument("--out", default="force.png")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    from viz_common import INK, INK2, MUTED, SURFACE
    from viz_sweep import style_plot

    cmap = LinearSegmentedColormap.from_list("s", ["#cfe0f5", "#6ea3e6", "#2a78d6", "#174f96", "#0b2a52"])
    fig, axes = plt.subplots(1, len(args.folders), figsize=(5.6 * len(args.folders), 4.4), dpi=150, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    rows = []
    for ax, folder in zip(axes[0], args.folders):
        style_plot(ax)
        config, rws, _ = load_sweep(folder)
        fx = config["fixed"]
        name = os.path.basename(folder.rstrip("/"))
        cases = []
        for r in rws.values():
            A = float(r["forcing_amp"])
            ed = float(r.get("eps_dot") or fx["eps_dot"])
            z = np.load(os.path.join(folder, "series", f"case_{int(r['case']):04d}.npz"))
            s, rms = z["t"] * ed, z["rms"]
            tipped = bool((rms >= args.tip).any())
            tip = float(s[np.argmax(rms >= args.tip)]) if tipped else np.nan
            late = s >= s[-1] - 5
            early = (s >= 2) & (s <= 5)
            floor = float(np.median(rms[late])) if not tipped else np.nan
            drift = floor / float(np.median(rms[early])) if not tipped and early.any() else np.nan
            seed = int(float(r.get("forcing_seed", fx.get("forcing_seed", 1))))
            cases.append((A, s, rms))
            rows.append(dict(folder=name, forcing_amp=A, forcing_seed=seed, status=r["status"], tipped=tipped,
                             tip_strain=tip, floor=floor, floor_over_A=floor / A if not tipped else np.nan,
                             floor_drift=drift, strain_end=float(s[-1])))
        mine = sorted((x for x in rows if x["folder"] == name), key=lambda x: (x["forcing_amp"], x["forcing_seed"]))
        print(f"\n{name}  (tip at rms >= {args.tip:g})")
        print(f"  {'A':>9s} {'seed':>4s} {'tipped':>6s} {'tip strain':>10s} {'floor':>9s} {'floor/A':>8s} {'drift':>6s} {'end':>5s}")
        for x in mine:
            print(f"  {x['forcing_amp']:9.3g} {x['forcing_seed']:>4d} {str(x['tipped']):>6s} {x['tip_strain']:10.2f} "
                  f"{x['floor']:9.3g} {x['floor_over_A']:8.3g} {x['floor_drift']:6.2f} {x['strain_end']:5.1f}")
        no = [x["forcing_amp"] for x in mine if not x["tipped"]]
        yes = [x["forcing_amp"] for x in mine if x["tipped"]]
        lo = max([a for a in no if not yes or a < min(yes)], default=np.nan)
        hi = min(yes, default=np.nan)
        if np.isfinite(lo) and np.isfinite(hi):
            fl = [x["floor"] for x in mine if x["forcing_amp"] == lo]
            print(f"  bracket A_c: {lo:.3g} - {hi:.3g} (geometric mean {np.sqrt(lo * hi):.3g}); floor at {lo:.3g}: "
                  f"{np.median(fl):.3g}")
        if any(a > lo for a in no if np.isfinite(lo)) or (yes and no and min(yes) < max(no)):
            print("  note: tipped and floor cases overlap in A (seed dependence)")
        norm = LogNorm(min(c[0] for c in cases), max(c[0] for c in cases))
        for A, s, rms in sorted(cases, key=lambda c: c[0]):
            ax.plot(s, rms, color=cmap(norm(A)), lw=1.2)
        ax.axhline(args.tip, color=MUTED, ls=":", lw=1)
        ax.set_yscale("log")
        ax.set_xlabel("Hencky strain ε", color=INK2, fontsize=9)
        ax.set_ylabel("rms(C − ⟨C⟩)", color=INK2, fontsize=9)
        r0 = next(iter(rws.values()))
        ed = float(fx.get("eps_dot", 0) or r0["eps_dot"])
        tr = float(fx.get("tau_R", 0) or r0["tau_R"])
        ax.set_title(f"{name}: Wi_d {ed:g}, Wi_R {ed * tr:.3g}", color=INK, fontsize=10, loc="left")
        cb = fig.colorbar(ScalarMappable(norm, cmap), ax=ax, pad=0.02)
        cb.set_label("forcing amplitude A", color=INK2, fontsize=8)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=MUTED, labelsize=7)
    fig.text(0.01, 0.005, f"Dotted: tipping level rms = {args.tip:g}. Runs that tipped end at the saturation stop.",
             fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(args.out, facecolor=SURFACE)
    with open(os.path.splitext(args.out)[0] + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.out} and {os.path.splitext(args.out)[0]}.csv")


if __name__ == "__main__":
    main()
