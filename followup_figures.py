"""Three follow-up-paper figures, from the runs in this folder.

  python followup_figures.py [mechanism] [bifurcation] [boundary]   (default: all three)
      [--root FOLDER] [--out FOLDER]

mechanism_cascade.png
    Mode amplitudes against strain in the two-mode (pair) runs at Z = 50, Wi 3.16 and 10
    (pair_fields_Z50_Wi*), each lattice mode followed along its Kelvin path through the KR
    remaps: the two seeded modes (1,3), (4,-1), their sum (5,2) and difference (3,-4), and
    later sums (6,5), (11,7), (16,9), (22,14), (38,23). Dashed: kelvin2_kr.py (seeded modes
    at linear order, sum mode at second order) from the same seed, to strain 1.7.
bifurcation_Z.png
    Structured-state and edge-state rms against Z at Wi 4.64 and 10 (branch_464.csv,
    branch_Z50.csv, edge_10_00*/edge.csv); grey band = no structured state found on
    continuation; blue band = homogeneous state linearly unstable (Arnoldi, base_464_*).
boundary_lifetimes.png
    (a) strain at decay of noise-forced structured states against Z at Wi 1.5, 4.64, 10,
    14.7 (life_lowZ_min, life_464_fold, life_Z50_all, life_147_fold); (b) the same against
    Wi at Z 20 and 25 (life_lowZ_leftWi*); (c) A_c against Z near the low-Z edge at Wi 1.35,
    1.8, 2.15 (lowZ_thr_Wi1.35b_s0, lowZ_thr_Wi1.8_s0, lowZ_thr_b_s0; early-stop searches).

Z = 1/(3 tau_R) with tau_d = 1. Writes PNGs and the CSVs behind them to --out (default:
the root folder).
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter

STYLE = {"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
         "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
         "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400,
         "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42}
N = 128


def letter(ax, s, dx=-0.18, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


# --- mechanism -------------------------------------------------------------------------
def mechanism(root, out):
    sys.path.insert(0, str(root))
    from kelvin2_kr import SecondOrder
    from kr_solver import Params

    modes = {"(1,3)": (1, 3), "(4,−1)": (4, -1), "(5,2)": (5, 2), "(3,−4)": (3, -4),
             "(6,5)": (6, 5), "(11,7)": (11, 7), "(16,9)": (16, 9), "(22,14)": (22, 14), "(38,23)": (38, 23)}
    runs = {"3.16": 2.5e-5, "10": 7.9e-3}
    data, k2 = {}, {}
    for Wi, amp in runs.items():
        p = Params("rolie_poly", eps_dot=float(Wi), tau_R=0.0066667, beta=0.045, eta_s=1e-3, D=1e-3,
                   N=N, log_conformation=False, L_max=0.0)
        so = SecondOrder(p)
        z = np.load(root / f"pair_fields_Z50_Wi{Wi}" / "fields" / "case_0000.npz")
        ed = float(z["eps_dot"]); t = z["t"]; L = z["lattice"]; dC = z["dC"]
        d = {"strain": ed * t, "rms": np.sqrt((dC[:, :3].astype(float) ** 2).mean(axis=(1, 2, 3)))}
        for lab in modes:
            d[lab] = np.full(len(t), np.nan)
        for i in range(len(t)):
            F = np.fft.fft2(dC[i, :3]) / N**2
            for lab, n0 in modes.items():
                k = so.k0(n0) * np.array([np.exp(-ed * t[i]), np.exp(ed * t[i])])
                nf = L[i].T @ k / (2 * np.pi); n = np.round(nf).astype(int)
                if np.abs(nf - n).max() < 1e-3 and np.abs(n).max() < N // 3:
                    d[lab][i] = 2 * np.sqrt((np.abs(F[:, n[0] % N, n[1] % N]) ** 2).mean())
        data[Wi] = pd.DataFrame(d)
        data[Wi].to_csv(out / f"mechanism_modes_Wi{Wi}.csv", index=False)
        parents, _ = so.seed("pair", amp)
        k2[Wi] = so.run(parents, 2.2, 400, record_every=2)[:2]

    C_MAIN, C_PART, C_SUM, C_DIFF = "#1f4e9c", "#d9822b", "#7b2cbf", "#9a9a9a"
    GEN = ["#7fc4b8", "#3fa196", "#1d7a70", "#0f544c", "#06332e"]
    GENL = ["(6,5)", "(11,7)", "(16,9)", "(22,14)", "(38,23)"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    fig.subplots_adjust(wspace=0.06, bottom=0.3)
    for ax, Wi in zip(axes, ("3.16", "10")):
        d = data[Wi]; st, ser = k2[Wi]
        ax.plot(d.strain, d.rms, color="0.78", lw=2.4, zorder=1)
        for lab, col in zip(GENL, GEN):
            ax.plot(d.strain, d[lab], color=col, lw=1.0, zorder=2)
        ax.plot(d.strain, d["(3,−4)"], color=C_DIFF, lw=1.0, zorder=2)
        ax.plot(d.strain, d["(1,3)"], color=C_MAIN, lw=1.6, zorder=3)
        ax.plot(d.strain, d["(4,−1)"], color=C_PART, lw=1.6, zorder=3)
        ax.plot(d.strain, d["(5,2)"], color=C_SUM, lw=2.0, zorder=4)
        m = st <= 1.7
        for lab in ("parent (1, 3)", "parent (4, -1)", "(1, 3)+(4, -1)"):
            ax.plot(st[m], ser[lab][m], color="k", lw=0.9, ls=(0, (2.5, 2)), zorder=5)
        ax.set_yscale("log"); ax.set_xlim(0, 4.5); ax.set_ylim(1e-9, 1.5); ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_xlabel("Hencky strain ε̇t"); ax.set_title(f"Wi = {Wi}")
    axes[0].set_ylabel("mode amplitude |δC|")
    handles = [Line2D([], [], color=C_MAIN, lw=1.6), Line2D([], [], color=C_PART, lw=1.6),
               Line2D([], [], color=C_SUM, lw=2.0), Line2D([], [], color=C_DIFF, lw=1.0),
               Line2D([], [], color=GEN[1], lw=1.0), Line2D([], [], color="0.78", lw=2.4),
               Line2D([], [], color="k", lw=0.9, ls=(0, (2.5, 2)))]
    labels = ["(1,3) seeded", "(4,−1) seeded", "(5,2) sum", "(3,−4) difference",
              "later sums (6,5)…(38,23)", "total rms", "second-order Kelvin"]
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    letter(axes[0], "a"); letter(axes[1], "b")
    fig.savefig(out / "mechanism_cascade.png"); plt.close(fig)


# --- bifurcation -------------------------------------------------------------------------
def bifurcation(root, out):
    def edge_median(path):
        e = pd.read_csv(path)
        return float(e.loc[e.refinement >= 1, "edge_rms"].median())

    rows = []
    for Wi, f in ((4.64, "branch_464.csv"), (10.0, "branch_Z50.csv")):
        b = pd.read_csv(root / f); b["Z"] = 1 / (3 * b.tau_R)
        for _, r in b.iterrows():
            dec = bool(r.decayed) if r.kind == "saturated" else False
            rows.append(dict(Wi=Wi, Z=r.Z, branch=r.kind, rms=np.nan if dec else r.rms, decayed=dec))
    for WiR, folder in ((0.04, "edge_10_004"), (0.03, "edge_10_003"), (0.025, "edge_10_0025")):
        rows.append(dict(Wi=10.0, Z=10 / (3 * WiR), branch="edge",
                         rms=edge_median(root / folder / "edge.csv"), decayed=False))
    tab = pd.DataFrame(rows).sort_values(["Wi", "branch", "Z"])
    tab.to_csv(out / "bifurcation_Z.csv", index=False)
    unconv10 = (10 / (3 * 0.135), 0.273)           # edge_10_0135, not converged
    onset464 = 4.64 / (3 * 0.0082)                 # homogeneous state unstable from here up

    C_SAT, C_EDGE = "#1f4e9c", "#c2410c"
    fs = plt.rcParams["legend.fontsize"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    fig.subplots_adjust(wspace=0.06)
    for ax, Wi in zip(axes, (4.64, 10.0)):
        t = tab[tab.Wi == Wi]
        sat = t[(t.branch == "saturated") & ~t.decayed]; edg = t[t.branch == "edge"]
        zfold = t[(t.branch == "saturated") & t.decayed].Z.max()
        ax.axvspan(12, zfold, color="0.9", lw=0, zorder=0)
        ax.text(np.sqrt(12.4 * zfold), 3e-3, "no structured state", rotation=90, ha="center", va="center", color="0.35", fontsize=fs)
        ax.plot(sat.Z, sat.rms, "o-", color=C_SAT, ms=4.5, lw=1.4, label="structured state", zorder=3)
        ax.plot(edg.Z, edg.rms, "o--", color=C_EDGE, mfc="white", ms=4.5, lw=1.2, label="edge state", zorder=3)
        if Wi == 4.64:
            ax.axvspan(onset464, 300, color="#dbe7f5", lw=0, zorder=0)
            ax.text(np.sqrt(onset464 * 300), 3e-3, "homogeneous state\nlinearly unstable", rotation=90,
                    ha="center", va="center", color=C_SAT, fontsize=fs)
        else:
            ax.plot(*unconv10, "o", color="0.55", mfc="white", ms=4.5, zorder=3, label="edge state, not converged")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(12, 300); ax.set_ylim(1e-5, 1.5)
        ax.xaxis.set_major_locator(FixedLocator([20, 50, 100, 200]))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("entanglement number Z"); ax.set_title(f"Wi = {Wi:g}")
    axes[0].set_ylabel("rms of δC"); axes[1].legend(loc="lower right")
    letter(axes[0], "a"); letter(axes[1], "b")
    fig.savefig(out / "bifurcation_Z.png"); plt.close(fig)


# --- boundary ------------------------------------------------------------------------------
def boundary(root, out):
    def life(f, Wi=None, Z=None):
        d = pd.read_csv(root / f)
        d["Z"] = 1 / (3 * d.tau_R) if "tau_R" in d else Z
        d["Wi"] = d.eps_dot if "eps_dot" in d else Wi
        d["life"] = np.where(d.tipped, d.tip_strain, d.strain_end)
        return d[["Wi", "Z", "forcing_seed", "tipped", "life", "strain_end"]]

    zside = pd.concat([life("life_lowZ_min.csv", Wi=1.5), life("life_464_fold.csv", Wi=4.64),
                       life("life_Z50_all.csv", Wi=10.0), life("life_147_fold.csv", Wi=14.7)])
    wside = pd.concat([life("life_lowZ_leftWi.csv", Z=25.0), life("life_lowZ_leftWi_b.csv", Z=25.0),
                       life("life_lowZ_leftWi_Z20.csv", Z=20.0)])
    pd.concat([zside.assign(side="low Z"), wside.assign(side="low Wi")]).to_csv(out / "lifetimes_boundary.csv", index=False)
    ac = []
    for Wi, f in ((1.35, "lowZ_thr_Wi1.35b_s0"), (1.8, "lowZ_thr_Wi1.8_s0"), (2.15, "lowZ_thr_b_s0")):
        s = pd.read_csv(root / f / "search.csv"); s["Z"] = 1 / (3 * s.tau_R); s["Wi"] = Wi
        ac.append(s[["Wi", "Z", "amp_lo", "amp_hi", "amp_c"]])
    ac = pd.concat(ac); ac.to_csv(out / "Ac_lowZ.csv", index=False)

    C = "#1f4e9c"; fs = plt.rcParams["legend.fontsize"]
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(7.2, 5.2))
    outer = fig.add_gridspec(2, 1, hspace=0.55, height_ratios=[1, 1.05])
    gt = outer[0].subgridspec(1, 4, wspace=0.1, width_ratios=[0.8, 0.9, 1.9, 0.9])
    gb = outer[1].subgridspec(1, 2, wspace=0.32)
    top = [fig.add_subplot(gt[0, i]) for i in range(4)]
    for ax, Wi in zip(top, (1.5, 4.64, 10.0, 14.7)):
        d = zside[zside.Wi == Wi]; Zs = np.sort(d.Z.unique()); span = Zs.max() - Zs.min()
        for z in Zs:
            g = d[np.isclose(d.Z, z)]; jit = z + 0.012 * span * rng.uniform(-1, 1, len(g)); dec = g.tipped.values
            ax.plot(jit[dec], g.life[dec], "o", color=C, ms=3.5, alpha=0.75, mec="none")
            ax.plot(jit[~dec], g.life[~dec], "^", color="white", mec=C, ms=4.5, mew=0.9)
            ax.text(z, 109, f"{dec.sum()}/{len(g)}", ha="center", va="bottom", fontsize=fs, color="0.3", rotation=90)
        ax.set_xlim(Zs.min() - 0.12 * span, Zs.max() + 0.12 * span); ax.set_ylim(0, 106)
        if Wi == 10.0:
            ax.set_xticks([18.5, 20.2, 22.2, 24.7, 27.8]); ax.set_xticklabels(["18.5", "20.2", "22.2", "24.7", "27.8"])
            ax.set_xticks([23.0, 23.8], minor=True)
        else:
            ax.set_xticks(Zs); ax.set_xticklabels([f"{z:.3g}" for z in Zs])
        ax.set_title(f"Wi = {Wi:g}", pad=34); ax.set_xlabel("Z")
        if ax is not top[0]:
            ax.tick_params(labelleft=False)
    top[0].set_ylabel("strain at decay"); letter(top[0], "a", dx=-0.45, dy=1.27)

    b = fig.add_subplot(gb[0, 0])
    for Z, col, off in ((25.0, "#1f4e9c", -0.006), (20.0, "#d9822b", 0.006)):
        d = wside[wside.Z == Z]
        for Wi in sorted(d.Wi.unique()):
            g = d[d.Wi == Wi]; dec = g.tipped.values; x = Wi + off + 0.003 * rng.uniform(-1, 1, len(g))
            b.plot(x[dec], g.life[dec], "o", color=col, ms=3.5, alpha=0.8, mec="none")
            b.plot(x[~dec], g.life[~dec], "^", color="white", mec=col, ms=4.5, mew=0.9)
        b.plot([], [], "o", color=col, ms=4, label=f"Z = {Z:g}")
    b.plot([], [], "^", color="white", mec="0.3", ms=4.5, label="structured at run end")
    b.set_xlabel("Weissenberg number Wi"); b.set_ylabel("strain at decay")
    b.set_ylim(0, 106); b.set_xlim(0.9, 1.12); b.set_xticks([0.9, 0.95, 1.0, 1.05, 1.1])
    b.legend(loc="upper left"); b.set_title("Low-Wi side: long chaotic transients"); letter(b, "b")

    c = fig.add_subplot(gb[0, 1])
    cc = {1.35: "#9ab8de", 1.8: "#4f7fc0", 2.15: "#1f3f80"}
    for Wi, g in ac.groupby("Wi"):
        c.errorbar(g.Z, g.amp_c, yerr=[g.amp_c - g.amp_lo, g.amp_hi - g.amp_c], fmt="o-", color=cc[Wi], ms=4, lw=1.2, capsize=0)
        last = g.sort_values("Z").iloc[-1]
        c.text(last.Z * 1.04, last.amp_c, f"Wi {Wi:g}", va="center", fontsize=fs, color=cc[Wi])
    c.set_xscale("log"); c.set_yscale("log"); c.set_xlim(13, 30); c.set_ylim(2e-3, 0.3)
    c.xaxis.set_major_locator(FixedLocator([14, 17, 20, 25]))
    c.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}")); c.xaxis.set_minor_formatter(NullFormatter())
    c.set_xlabel("entanglement number Z"); c.set_ylabel(r"threshold amplitude $A_c$")
    c.set_title(r"$A_c$ rises to ~0.1 at the low-Z edge"); letter(c, "c")
    fig.savefig(out / "boundary_lifetimes.png"); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="*", default=["mechanism", "bifurcation", "boundary"])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    out = args.out or args.root
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    for w in args.which:
        {"mechanism": mechanism, "bifurcation": bifurcation, "boundary": boundary}[w](args.root, out)
        print("wrote", w)


if __name__ == "__main__":
    main()
