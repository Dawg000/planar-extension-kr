"""Lattice modes of saved sweep_kr.py fields followed along their Kelvin paths: the cascade
diagnostic for mode-seeded (and any other) runs.

  python modes_kr.py FOLDER [--case 0] [--track "1,3 4,-1 5,2"] [--top 4] [--list-every 0.25]
      [--strain-max 4] [--kelvin ORDER] [--kelvin-strain 2] [--plot out.png] [--csv out.csv]

A Fourier mode of the perturbation keeps its identity under the base flow: its wavevector is
carried as k(t) = (kx0 e^(-eps_dot t), ky0 e^(eps_dot t)) and the KR remaps only relabel
which lattice point it sits on. Here every mode is named by its lattice index n at t = 0
(the label of sweep_kr.py --init-mode and kelvin_kr.py); in each saved frame the code finds
that mode's current lattice point from the frame's lattice A(t). Its amplitude is
2 x rms over xx, xy, yy of its Fourier coefficient (the size of one +-n pair).

  * --track: labels to follow (default: the seeded modes from FOLDER/init_mode, with their
    sum and difference; a run without --init-mode needs --track).
  * listing: every --list-every strain, the --top strongest modes, each marked "= a + b"
    when it is the sum of two modes that were among the strongest earlier (the cascade's
    signature), or "harmonic of a" when it is a multiple of one.
  * --kelvin ORDER (2 or 3): overlay kelvin2_kr.py's weakly nonlinear expansion from the same
    seed (needs --init-mode runs, non-log, L_max = 0), to --kelvin-strain.
  * --plot: amplitudes against strain (log), total rms in grey, expansion dashed.
  * --csv: the tracked amplitudes per frame.
Labels drift to large integers at late strains: a mode now at moderate |k| started at a
large kx0 (it has been compressed by e^(-eps_dot t)); that is bookkeeping, not physics.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def load_frames(folder, case=0):
    z = np.load(os.path.join(folder, "fields", f"case_{case:04d}.npz"))
    return dict(t=z["t"], L=z["lattice"], dC=z["dC"], eps_dot=float(z["eps_dot"]))


def k0_of(L0, n):
    """Initial wavevector of lattice label n: k0 = 2 pi L0^-T n."""
    return 2 * np.pi * np.linalg.solve(L0.T, np.asarray(n, float))


def label_of(L0, Lt, ed, t, idx):
    """Initial label of the lattice point idx in the frame with lattice Lt at time t."""
    k = 2 * np.pi * np.linalg.solve(Lt.T, np.asarray(idx, float))
    k0 = k * np.array([np.exp(ed * t), np.exp(-ed * t)])
    n0 = np.round(L0.T @ k0 / (2 * np.pi)).astype(int)
    if n0[0] < 0 or (n0[0] == 0 and n0[1] < 0):
        n0 = -n0
    return (int(n0[0]), int(n0[1]))


def spectrum(dC):
    """Amplitude per lattice point (2 rms over xx, xy, yy of the Fourier coefficient)."""
    N = dC.shape[-1]
    F = np.fft.fft2(dC[:3].astype(float)) / N**2
    return 2 * np.sqrt((np.abs(F) ** 2).mean(axis=0))


def track(fr, labels, strain_max=np.inf):
    ed, t, L, dC = fr["eps_dot"], fr["t"], fr["L"], fr["dC"]
    N = dC.shape[-1]
    L0 = L[0]
    K0 = {lab: k0_of(L0, lab) for lab in labels}
    out = {"strain": ed * t, "rms": np.sqrt((dC[:, :3].astype(float) ** 2).mean(axis=(1, 2, 3)))}
    for lab in labels:
        out[lab] = np.full(len(t), np.nan)
    for i in range(len(t)):
        if ed * t[i] > strain_max:
            break
        P = spectrum(dC[i])
        for lab in labels:
            k = K0[lab] * np.array([np.exp(-ed * t[i]), np.exp(ed * t[i])])
            nf = L[i].T @ k / (2 * np.pi)
            n = np.round(nf).astype(int)
            if np.abs(nf - n).max() < 1e-3 and np.abs(n).max() < N // 3:
                out[lab][i] = P[n[0] % N, n[1] % N]
    return pd.DataFrame(out)


def dominant(fr, top=4, every=0.25, strain_max=np.inf):
    """[(strain, rms, [(label, amp, note)])] every `every` strain."""
    ed, t, L, dC = fr["eps_dot"], fr["t"], fr["L"], fr["dC"]
    N = dC.shape[-1]
    seen, out, next_s = [], [], 0.0
    for i in range(len(t)):
        s = ed * t[i]
        if s > strain_max:
            break
        if s + 1e-9 < next_s:
            continue
        next_s = s + every
        P = spectrum(dC[i])
        P[0, 0] = 0
        idx = np.argsort(P.ravel())[::-1]
        rows, got = [], set()
        for j in idx:
            a, b = np.unravel_index(j, P.shape)
            a = a if a < N // 2 else a - N
            b = b if b < N // 2 else b - N
            lab = label_of(L[0], L[i], ed, t[i], (a, b))
            if lab in got:
                continue  # +-n of the same mode
            got.add(lab)
            note = ""
            known = seen + [r[0] for r in rows]  # earlier frames and stronger modes in this one
            if lab not in seen:  # annotate only modes appearing for the first time
                for p in known:
                    for m in (2, 3, 4, 5):
                        if lab in ((m * p[0], m * p[1]), (-m * p[0], -m * p[1])):
                            note = f"{m} x {p}"
                            break
                    if note:
                        break
                if not note:
                    for ii, p in enumerate(known):
                        for q in known[ii:]:
                            for sgn in (1, -1):
                                r = (p[0] + sgn * q[0], p[1] + sgn * q[1])
                                if r == lab or r == (-lab[0], -lab[1]):
                                    note = f"= {p} {'+' if sgn > 0 else '-'} {q}"
                                    break
                            if note:
                                break
                        if note:
                            break
                if not note and seen:
                    note = "new"
            rows.append((lab, float(P[a % N, b % N]), note))
            if len(rows) == top:
                break
        for lab, *_ in rows:
            if lab not in seen:
                seen.append(lab)
        out.append((s, float(np.sqrt((dC[i, :3].astype(float) ** 2).mean())), rows))
    return out


def seed_info(folder, case=0):
    p = os.path.join(folder, "init_mode", f"case_{case:04d}.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def kelvin_overlay(folder, case, order, strain, labels):
    sys.path.insert(0, HERE)
    from kelvin2_kr import SecondOrder
    from kr_solver import Params
    from viz_sweep import load_sweep

    config, rows, _ = load_sweep(folder)
    row = dict(rows[case])
    res = os.path.join(folder, "results.csv")
    if os.path.exists(res):  # the per-case values (amp, swept parameters) as the run recorded them
        r = pd.read_csv(res)
        r = r[r["case"] == case] if "case" in r else r.iloc[[case]]
        if len(r):
            row.update({k: v for k, v in r.iloc[0].items() if pd.notna(v)})
    fixed = dict(config.get("fixed", {}))

    def get(k, d=None):
        for src in (row, fixed, config):
            v = src.get(k)
            if v not in ("", None) and not (isinstance(v, float) and np.isnan(v)):
                return float(v)
        if d is None:
            raise SystemExit(f"--kelvin: no value of {k} in {folder}")
        return float(d)
    if str(fixed.get("log_conformation", row.get("log_conformation", False))).lower() == "true" or get("L_max", 0):
        raise SystemExit("--kelvin needs non-log conformation and L_max = 0")
    p = Params(config.get("model", "rolie_poly"), eps_dot=get("eps_dot"), tau_R=get("tau_R"),
               beta=get("beta", 0.045), eta_s=get("eta_s", 1e-3), D=get("D", 1e-3), N=int(get("N", 128)),
               log_conformation=False, L_max=0.0)
    info = seed_info(folder, case)
    if info is None:
        raise SystemExit("--kelvin needs a run started with --init-mode")
    so = SecondOrder(p)
    parents, _ = so.seed(info["spec"], get("amp"))
    st, ser, tot = so.run_orders(parents, order, strain, 200, record_every=1)
    canon = lambda n: n if (n[0] > 0 or (n[0] == 0 and n[1] >= 0)) else (-n[0], -n[1])
    return st, {lab: tot[canon(lab)] for lab in labels if canon(lab) in tot}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--case", type=int, default=0)
    ap.add_argument("--track", help='labels, e.g. "1,3 4,-1 5,2"')
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--list-every", type=float, default=0.25)
    ap.add_argument("--strain-max", type=float, default=4.0)
    ap.add_argument("--kelvin", type=int, choices=(2, 3))
    ap.add_argument("--kelvin-strain", type=float, default=2.0)
    ap.add_argument("--plot")
    ap.add_argument("--csv")
    args = ap.parse_args(argv)

    fr = load_frames(args.folder, args.case)
    info = seed_info(args.folder, args.case)
    if args.track:
        labels = [tuple(int(x) for x in s.split(",")) for s in args.track.split()]
    elif info:
        seeds = [tuple(m["n"]) for m in info["modes"]]
        labels = list(seeds)
        if len(seeds) == 2:
            (a, b) = seeds
            labels += [(a[0] + b[0], a[1] + b[1]), (a[0] - b[0], a[1] - b[1])]
    else:
        raise SystemExit("no init_mode record: give --track")
    if info:
        print(f"seed '{info['spec']}': " + ", ".join(f"{tuple(m['n'])} at {m['angle_deg']:.1f} deg, gain {m['gain']:.3g}"
                                                    for m in info["modes"]))
    print(f"dominant modes every {args.list_every} strain (initial lattice labels):")
    for s, rms, rows in dominant(fr, args.top, args.list_every, args.strain_max):
        print(f"  strain {s:5.2f}  rms {rms:.2e}  " + "; ".join(
            f"{lab} {a:.1e}" + (f" [{note}]" if note else "") for lab, a, note in rows))

    d = track(fr, labels, args.strain_max)
    if args.csv:
        d.rename(columns={lab: str(lab) for lab in labels}).to_csv(args.csv, index=False)
        print("tracked amplitudes ->", args.csv)
    ov = kelvin_overlay(args.folder, args.case, args.kelvin, args.kelvin_strain, labels) if args.kelvin else None
    if ov:
        st, ser = ov
        print(f"order-{args.kelvin} expansion vs fields (measured / predicted):")
        for s_ in np.arange(0.25, args.kelvin_strain + 1e-9, 0.25):
            i = int(np.argmin(np.abs(d.strain - s_)))
            j = int(np.argmin(np.abs(st - d.strain[i])))
            print(f"  strain {d.strain[i]:4.2f}  " + "  ".join(
                f"{lab} {d[lab][i]:.2e}/{ser[lab][j]:.2e}" for lab in labels if lab in ser))
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.0, 3.2))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.plot(d.strain, d.rms, color="0.78", lw=2.2, label="total rms")
        cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for i, lab in enumerate(labels):
            c = cols[i % len(cols)]
            ax.plot(d.strain, d[lab], color=c, lw=1.4, label=str(lab))
            if ov and lab in ov[1]:
                ax.plot(ov[0], ov[1][lab], color=c, lw=0.9, ls=(0, (2.5, 2)))
        ax.set_yscale("log")
        ax.set_xlim(0, args.strain_max)
        lo = np.nanmin(d[labels].replace(0, np.nan).values)
        ax.set_ylim(max(lo, 1e-10), 2 * np.nanmax(d.rms))
        ax.set_xlabel("Hencky strain")
        ax.set_ylabel("mode amplitude |δC|")
        title = os.path.basename(os.path.normpath(args.folder))
        ax.set_title(title + (f" (dashed: order-{args.kelvin} Kelvin)" if ov else ""), loc="left", fontsize=9)
        ax.legend(frameon=False, fontsize=7, ncol=2)
        fig.savefig(args.plot, dpi=300, bbox_inches="tight")
        print("plot ->", args.plot)


if __name__ == "__main__":
    main()
