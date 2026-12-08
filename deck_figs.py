"""Figures for the overview talk (one style, large type). Reads csv/npz files from the
project folder; writes PNGs to --out.

  python deck_figs.py --data /path/to/planar_extension_KR --newton newton_Z50 --out deck
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon
from matplotlib.ticker import NullFormatter, NullLocator

from kr_solver import kr_lattice
from viz_common import DIVERGING, GRID, INK, INK2, MUTED, SERIES, SURFACE, TiledField, cell_outline

BLUE, ORANGE, GREEN, AMBER = SERIES[0], SERIES[1], SERIES[2], SERIES[3]
plt.rcParams.update({
    "font.size": 15, "axes.labelsize": 16, "axes.titlesize": 16, "legend.fontsize": 13,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.4,
})
WID = "Wi_d = ε̇τ_d"
WIR = "Wi_R = ε̇τ_R"


def log_ticks(ax, x=None, y=None):
    """Explicit major ticks on log axes, no minor labels."""
    for axis, vals in ((ax.xaxis, x), (ax.yaxis, y)):
        if vals is None:
            continue
        axis.set_major_locator(matplotlib.ticker.FixedLocator(vals))
        axis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{v:g}" for v in vals]))
        axis.set_minor_locator(NullLocator())


def rows(path):
    return list(csv.DictReader(open(path)))


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def planar_extension(out):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    x = np.linspace(0.06, 2.2, 300)
    for c in (0.08, 0.25, 0.55, 1.0):
        for sx in (1, -1):
            for sy in (1, -1):
                y = c / x
                m = y < 2.2
                ax.plot(sx * x[m], sy * y[m], color=MUTED, lw=1.3)
    for sx in (1, -1):  # arrows: in along y, out along x
        ax.add_patch(FancyArrowPatch((sx * 1.1, 0), (sx * 2.1, 0), arrowstyle="-|>", mutation_scale=22, color=BLUE, lw=3))
        ax.add_patch(FancyArrowPatch((0, sx * 2.1), (0, sx * 1.1), arrowstyle="-|>", mutation_scale=22, color=BLUE, lw=3))
    sq = np.array([[-0.45, -0.45], [0.45, -0.45], [0.45, 0.45], [-0.45, 0.45]])
    ax.add_patch(Polygon(sq, closed=True, fill=False, ec=INK2, lw=2, ls="--"))
    e = np.exp(0.7)
    ax.add_patch(Polygon(sq * [e, 1 / e], closed=True, fc=ORANGE, alpha=0.25, ec=ORANGE, lw=2.5))
    ax.text(0, -2.45, "v = ε̇ (x, −y): stretched along x, compressed along y", ha="center", fontsize=14, color=INK2)
    ax.text(0.95, 0.55, "fluid element\nafter strain ε̇t", fontsize=12, color=ORANGE)
    ax.set_xlim(-2.3, 2.3); ax.set_ylim(-2.6, 2.3); ax.set_aspect("equal")
    save(fig, out, "planar_extension.png")


def tube(out):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    t = np.linspace(0, 1, 400)
    rng = np.random.default_rng(3)
    wig = np.cumsum(rng.standard_normal(400)) * 0.012
    wig -= np.linspace(wig[0], wig[-1], 400)
    specs = [("at rest", 0.0, 1.0, "random orientation"),
             ("Wi_d > 1: oriented", 1.0, 1.0, "tube aligned with flow\n(relaxes by reptation, τ_d)"),
             ("Wi_R > 1: stretched", 1.0, 1.6, "chain stretched in its tube\n(retracts in τ_R ≪ τ_d)")]
    for ax, (title, align, stretch, note) in zip(axs, specs):
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([]); ax.set_yticks([])
        ang = (1 - align) * 0.9
        L = 1.0 * stretch
        xs = (t - 0.5) * L
        ys = 0.08 * np.sin(2 * np.pi * 3 * t) * (1.3 - align * 0.5) / stretch + wig * (1.4 - align * 0.6) / stretch
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        for off in (0.13, -0.13):
            p = R @ np.vstack([xs, np.full_like(xs, off)])
            ax.plot(p[0], p[1], color=MUTED, lw=1.8)
        p = R @ np.vstack([xs, ys])
        ax.plot(p[0], p[1], color=ORANGE if stretch > 1 else BLUE, lw=3)
        ax.set_xlim(-0.9, 0.9); ax.set_ylim(-0.6, 0.6); ax.set_aspect("equal")
        ax.set_title(title, color=INK)
        ax.text(0, -0.55, note, ha="center", va="top", fontsize=12, color=INK2)
    save(fig, out, "tube.png")


def kr_cell(out):
    lat = kr_lattice("golden")
    A0 = lat.R
    eps = lat.eps_p
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, (s, title) in zip(axs, [(0, "start of a period"), (eps / 2, f"strain {eps / 2:.2f}"),
                                    (eps, f"strain {eps:.3f}: remap")]):
        A = np.diag([np.exp(s), np.exp(-s)]) @ A0
        ax.grid(False)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        pts = np.array([A @ [i, j] for i in range(-8, 9) for j in range(-8, 9)])
        ax.plot(pts[:, 0], pts[:, 1], "o", color=MUTED, ms=4)
        c = cell_outline(A)
        ax.fill(c[0], c[1], color=BLUE, alpha=0.18)
        ax.plot(c[0], c[1], color=BLUE, lw=2.4)
        if s == eps:
            c0 = cell_outline(A0)
            ax.plot(c0[0], c0[1], color=ORANGE, lw=2.6, ls="--")
            ax.text(0, -1.75, "same lattice of points: redraw the\noriginal cell (dashed) and carry on",
                    ha="center", fontsize=12, color=ORANGE)
        ax.plot(0, 0, "+", color=INK, ms=10, mew=2)
        ax.set_xlim(-1.6, 1.6); ax.set_ylim(-2.2, 1.25); ax.set_aspect("equal")
        ax.set_title(title, color=INK)
    save(fig, out, "kr_cell.png")


def tongue(out, data):
    r = rows(os.path.join(data, "gain_onset_map.csv"))
    wd = np.array([float(x["Wi_d"]) for x in r]); wr = np.array([float(x["Wi_R"]) for x in r])
    G = np.array([float(x["G_max"]) for x in r]); grow = np.array([x["growing"] == "True" for x in r])
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    sc = ax.scatter(wd[~grow], wr[~grow], c=np.log10(G[~grow]), cmap="Blues", vmin=0, vmax=6, s=110,
                    edgecolor=INK2, lw=0.6, zorder=3, label="decays (stable)")
    ax.scatter(wd[grow], wr[grow], marker="^", s=120, color=ORANGE, edgecolor=INK, lw=0.6, zorder=4,
               label="grows from tiny noise (unstable)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(WID); ax.set_ylabel(WIR)
    cb = fig.colorbar(sc, ax=ax, shrink=0.85)
    cb.set_label("transient gain  log₁₀ G", color=INK2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    log_ticks(ax, x=[2, 3, 5, 10, 16], y=[0.004, 0.006, 0.008, 0.01])
    save(fig, out, "tongue.png")


def decay_grow(out, data):
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    for case, col, lab in ((0, BLUE, "kick 1.2×10⁻⁵: decays"), (1, ORANGE, "kick 2.4×10⁻⁵: grows")):
        d = np.load(os.path.join(data, "viz_B_straddle_464", "series", f"case_{case:04d}.npz"))
        ax.semilogy(d["t"] * 4.64, d["rms"], color=col, label=lab)
    ax.set_xlabel("strain ε̇t"); ax.set_ylabel("size of the disturbance (rms)")
    ax.set_ylim(1e-7, 1); ax.set_xlim(0, 12)
    ax.legend(loc="center right")
    ax.set_title("Wi_d 4.64, Wi_R 0.025: same noise, two amplitudes", fontsize=14, color=INK2)
    save(fig, out, "decay_grow.png")


def snapshot(out, data):
    d = np.load(os.path.join(data, "viz_B_straddle_464", "fields", "case_0001.npz"))
    A_all = d["lattice"]
    ok = np.where(np.all(np.isclose(A_all, A_all[0], atol=1e-9), axis=(1, 2)))[0]
    f = ok[-1]
    dxx = d["dC"][f][0].astype(float)
    A = A_all[f]
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.grid(False); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    v = np.percentile(np.abs(dxx), 99)
    tf = TiledField(ax, (-0.9, 0.9, -0.9, 0.9), cmap=DIVERGING, vmin=-v, vmax=v)
    tf.draw(dxx, A)
    c = cell_outline(A)
    ax.plot(c[0], c[1], color=INK2, lw=1.2)
    cb = fig.colorbar(tf.images[0], ax=ax, shrink=0.8)
    cb.set_label("τ_xx − ⟨τ_xx⟩  (units of G₀)", color=INK2)
    ax.set_title(f"structured state, strain {d['t'][f] * 4.64:.1f}", color=INK)
    save(fig, out, "snapshot.png")


def threshold_map(out, data):
    r = [x for x in rows(os.path.join(data, "threshold_map.csv")) if x["kind"] == "bracket"]
    wd = np.array([float(x["Wi_d"]) for x in r]); wr = np.array([float(x["Wi_R"]) for x in r])
    a = np.array([float(x["amp_c"]) for x in r])
    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    sc = ax.scatter(wd, wr, c=np.log10(a), cmap="viridis", s=130, edgecolor=INK2, lw=0.5, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(WID); ax.set_ylabel(WIR)
    cb = fig.colorbar(sc, ax=ax, shrink=0.85)
    cb.set_label("threshold kick  log₁₀ amp_c", color=INK2)
    i = np.argmin(a)
    ax.annotate(f"lowest: {a[i]:.0e}", (wd[i], wr[i]), xytext=(18, 14), textcoords="offset points", fontsize=12,
                color=INK, arrowprops=dict(arrowstyle="-", color=INK2))
    log_ticks(ax, x=[1.5, 2, 3, 5, 10, 20, 30], y=[0.0125, 0.025, 0.05, 0.1])
    save(fig, out, "threshold_map.png")


def transient(out, data):
    r = [x for x in rows(os.path.join(data, "budget_A_transient.csv")) if x["case"] == "1"]
    s = np.array([float(x["strain"]) for x in r]); rms = np.array([float(x["rms"]) for x in r])
    g = rms / rms[0]
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.semilogy(s, g, color=BLUE)
    i = np.argmax(g)
    ax.plot(s[i], g[i], "o", color=ORANGE, ms=10, zorder=4)
    ax.annotate(f"peak gain G = {g[i]:.0f}\nat strain {s[i]:.1f}", (s[i], g[i]), xytext=(2.0, 400), textcoords="data",
                fontsize=14, color=INK, arrowprops=dict(arrowstyle="-", color=INK2))
    ax.set_ylim(0.05, 1500)
    ax.axhline(1, color=MUTED, lw=1.2, ls="--")
    ax.set_xlabel("strain ε̇t"); ax.set_ylabel("rms(t) / rms(0)")
    ax.set_title("a tiny disturbance (10⁻¹⁰), Wi_d 4.64, Wi_R 0.025", fontsize=14, color=INK2)
    ax.text(s[-1], g[-1] * 1.6, "…then decays", ha="right", fontsize=13, color=INK2)
    save(fig, out, "transient.png")


def threshold_law(out, data):
    r = rows(os.path.join(data, "gain_vs_threshold.csv"))
    G = np.array([float(x["G"]) for x in r]); a = np.array([float(x["amp_c"]) for x in r])
    k, b = np.polyfit(np.log(G), np.log(a), 1)
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    ax.loglog(G, a, "o", color=BLUE, ms=8, mec=SURFACE, mew=0.8, zorder=3, label=f"{len(G)} measured thresholds")
    gg = np.geomspace(G.min() / 1.5, G.max() * 1.5, 50)
    ax.loglog(gg, np.exp(b) * gg**k, color=INK, lw=2, label=f"amp_c = {np.exp(b):.1f} G^{k:.2f}")
    ax.set_xlabel("transient gain G (from a tiny-disturbance run)")
    ax.set_ylabel("threshold kick amp_c")
    ax.legend(loc="upper right")
    print(f"threshold law fit: {np.exp(b):.2f} G^{k:.3f}, n = {len(G)}, amp_c span {np.log10(a.max() / a.min()):.1f} decades")
    save(fig, out, "threshold_law.png")


def budget(out, data):
    r = [x for x in rows(os.path.join(data, "budget_A_transient.csv")) if x["case"] == "1"]
    s = np.array([float(x["strain"]) for x in r]); rms = np.array([float(x["rms"]) for x in r])
    sel = (s > 0.1) & (s <= s[np.argmax(rms)])
    terms = [("feedback", "elastic feedback\n(flow driven by the\nfluctuation's own stress)"),
             ("retraction", "chain retraction + CCR"),
             ("base", "passive stretching\nby the imposed flow"),
             ("reptation", "reptation"), ("diffusion", "stress diffusion"), ("nl_stretch", "nonlinear stretching")]
    vals = [np.mean([float(x[k]) for x, m in zip(r, sel) if m]) for k, _ in terms]
    tot = np.mean([float(x["sum"]) for x, m in zip(r, sel) if m])
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    y = np.arange(len(terms))[::-1]
    cols = [ORANGE if v > 0 else BLUE for v in vals]
    ax.barh(y, vals, color=cols, height=0.62)
    for yi, v in zip(y, vals):
        ax.text(v + (0.6 if v >= 0 else -0.6), yi, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=13)
    ax.set_yticks(y); ax.set_yticklabels([t for _, t in terms], fontsize=12)
    ax.axvline(0, color=INK2, lw=1.2)
    ax.set_xlabel("contribution to the growth rate (per unit strain)")
    ax.set_title(f"growth phase, Wi_d 4.64, Wi_R 0.025: net {tot:+.1f}", fontsize=14, color=INK2)
    ax.grid(axis="y", visible=False)
    lim = max(abs(min(vals)), max(vals)) * 1.35
    ax.set_xlim(-lim, lim)
    print("budget means:", dict(zip([k for k, _ in terms], np.round(vals, 2))), "sum", round(tot, 2))
    save(fig, out, "budget.png")


def stress(out, data):
    r = rows(os.path.join(data, "stress_sat.csv"))
    z50 = [float(x["ratio"]) for x in r if x["case"].startswith("z50_jdp_params_s")]
    pick = lambda key: [float(x["ratio"]) for x in r if x["case"].startswith(key)]
    bars = [("homogeneous", 1.0, 0.0, MUTED),
            ("(10, 0.067)\n5 seeds", np.mean(z50), np.std(z50), ORANGE),
            ("(4.64, 0.025)", pick("viz_B_straddle_464")[0], 0, ORANGE),
            ("(4.76, 0.0048)\ninside tongue", pick("viz_C_tongue")[0], 0, ORANGE)]
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ax.text(2, 1.08, "structured state at (Wi_d, Wi_R)", ha="center", fontsize=13, color=ORANGE)
    x = np.arange(len(bars))
    ax.bar(x, [b[1] for b in bars], yerr=[b[2] for b in bars], color=[b[3] for b in bars], width=0.6, capsize=6)
    for xi, b in zip(x, bars):
        ax.text(xi, b[1] + 0.03, f"{b[1]:.2f}", ha="center", fontsize=14)
    ax.set_xticks(x); ax.set_xticklabels([b[0] for b in bars], fontsize=13)
    ax.set_ylabel("tensile stress ⟨τ_xx − τ_yy⟩\nrelative to homogeneous")
    ax.set_ylim(0, 1.2); ax.grid(axis="x", visible=False)
    print("stress ratios:", [round(b[1], 3) for b in bars], "z50 sd", round(np.std(z50), 3))
    save(fig, out, "stress.png")


def escape(out, data):
    r = [x for x in rows(os.path.join(data, "force_escape.csv")) if x["folder"] == "force_Z50_escape"]
    t = np.array([float(x["tip_strain"]) if x["tipped"] == "True" else float(x["strain_end"]) for x in r])
    ev = np.array([x["tipped"] == "True" for x in r])
    o = np.argsort(t); t, ev = t[o], ev[o]
    n = len(t); S = 1.0; ts, Ss = [0], [1.0]
    for i, (ti, e) in enumerate(zip(t, ev)):
        if e:
            S *= 1 - 1 / (n - i)
            ts += [ti, ti]; Ss += [Ss[-1], S]
    ts.append(t.max()); Ss.append(S)
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.plot(ts, Ss, color=INK, lw=2.2, label="simulations (20 noise seeds)")
    tt = np.linspace(0, 125, 300)
    ax.plot(tt, np.where(tt < 13, 1, np.exp(-(tt - 13) / 60)), color=ORANGE, ls="--",
            label="wait 13, then constant rate\n(mean wait 60)")
    ax.set_xlabel("strain ε̇t"); ax.set_ylabel("fraction not yet tipped")
    ax.set_ylim(0, 1.05); ax.legend(loc="upper right")
    ax.set_title(f"continuous noise just above its threshold; {ev.sum()} of {n} tipped by strain 120", fontsize=13, color=INK2)
    save(fig, out, "escape.png")


def bifurcation(out):
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.0), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    p = np.linspace(0, 1, 300)
    onset, fold = 0.08, 0.82
    ax.plot([onset, 1.0], [0, 0], color=BLUE, lw=3.5, label="homogeneous (stable)")
    ax.plot([0, onset], [0, 0], color=BLUE, lw=2.5, ls=":")
    sat = 0.55 + 0.25 * np.sqrt(np.clip((fold - p) / fold, 0, None))
    edge = 0.55 - 0.55 * np.sqrt(np.clip((fold - p) / (fold - onset), 0, None))
    m = (p >= 0) & (p <= fold)
    ax.plot(p[m], sat[m], color=ORANGE, lw=3.5, label="structured (stable)")
    me = (p >= onset) & (p <= fold)
    ax.plot(p[me], edge[me], color=INK, lw=2.5, ls="--", label="edge state (unstable)")
    ax.plot(fold, 0.55, "o", color=INK, ms=9)
    ax.annotate("fold", (fold, 0.55), xytext=(8, -4), textcoords="offset points", fontsize=14)
    ax.annotate("linear onset", (onset, 0), xytext=(-5, 18), textcoords="offset points", fontsize=13)
    ax.axvspan(onset, fold, color=AMBER, alpha=0.12)
    ax.text((onset + fold) / 2, 0.97, "bistable", ha="center", fontsize=14, color=INK2)
    ax.set_xlabel("parameter (e.g. Wi_R)"); ax.set_ylabel("size of structure")
    ax.set_xlim(0, 1); ax.set_ylim(-0.08, 1.05)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=12, frameon=False)
    ax = axs[1]
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    x = np.linspace(-1.2, 2.3, 400)
    V = 0.9 * x**2 * (x - 1.6)**2 - 0.25 * x
    ax.plot(x, V, color=INK2, lw=3)
    ax.plot(0.0, 0.9 * 0 * 1 + 0, "o", color=BLUE, ms=14)
    xe = x[(x > 0.3) & (x < 1.3)][np.argmax(V[(x > 0.3) & (x < 1.3)])]
    ax.plot(xe, 0.9 * xe**2 * (xe - 1.6)**2 - 0.25 * xe, "o", color=INK, ms=12)
    xs = x[x > 1.2][np.argmin(V[x > 1.2])]
    ax.plot(xs, 0.9 * xs**2 * (xs - 1.6)**2 - 0.25 * xs, "o", color=ORANGE, ms=14)
    ax.text(0.0, -0.45, "homogeneous", ha="center", fontsize=13, color=BLUE)
    ax.text(xs, -0.85, "structured", ha="center", fontsize=13, color=ORANGE)
    ax.text(xe, 0.62, "edge state\n(lowest point\non the ridge)", ha="center", fontsize=12, color=INK)
    ax.set_ylim(-1.1, 1.6)
    ax.set_title("two valleys and a ridge", color=INK)
    save(fig, out, "bifurcation.png")


def edge_track(out, data):
    d = np.load(os.path.join(data, "edge_Z50", "series", "case_0000.npz"))
    s = d["t"] * 10
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.semilogy(s, d["rms"], color=INK, label="edge trajectory (bisection)")
    ax.axhline(0.47, color=ORANGE, ls="--", lw=2, label="structured state (rms 0.47)")
    ax.set_xlabel("strain ε̇t"); ax.set_ylabel("rms")
    ax.set_ylim(3e-3, 1.5); ax.legend(loc="lower right")
    ax.set_title("Wi_d 10, Wi_R 0.067: the trajectory settles onto the edge state", fontsize=13, color=INK2)
    save(fig, out, "edge_track.png")


# Exact (Newton) edge states on the tongue side; on the fold side (Wi_R >= 0.035) the tracked edge
# trajectory is unsteady and Newton converges to steady states with 2-3 unstable directions, which
# are not the edge state, so the tracked rms is shown there instead.
EXACT_464 = {0.0084: 1.2304e-05, 0.009: 1.7228e-05, 0.010: 2.8733e-05, 0.0125: 8.5343e-05, 0.0177: 4.6557e-04,
             0.025: 2.6215e-03}
TRACKED_464 = {0.035: 0.0299, 0.05: 0.0595, 0.06: 0.0828, 0.07: 0.1359}


def branches(out, data):
    r = rows(os.path.join(data, "branch_464.csv"))
    sat = [(float(x["Wi_R"]), float(x["rms"])) for x in r if x["kind"] == "saturated" and x["decayed"] == "False"]
    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    ax.axvspan(0.0068, 0.0077, color=BLUE, alpha=0.15)
    ax.text(0.0072, 2.4e-6, "onset", ha="center", fontsize=12, color=BLUE)
    ax.axvspan(0.08, 0.09, color=ORANGE, alpha=0.15)
    ax.text(0.085, 2.4e-6, "fold", ha="center", fontsize=12, color=ORANGE)
    w, v = zip(*sorted(sat))
    ax.loglog(w, v, "s-", color=ORANGE, ms=8, label="structured state")
    w, v = zip(*sorted(EXACT_464.items()))
    ax.loglog(w, v, "o--", color=INK, ms=8, mfc=SURFACE, label="edge state (exact, steady)")
    w2, v2 = zip(*sorted(TRACKED_464.items()))
    ax.loglog([w[-1]] + list(w2), [v[-1]] + list(v2), ":", color=INK, lw=2)
    ax.loglog(w2, v2, "D", color=INK, ms=7, label="edge state (tracked, unsteady)")
    ax.set_xlabel(WIR); ax.set_ylabel("rms of the state")
    ax.set_title("Wi_d 4.64", fontsize=14, color=INK2)
    ax.set_ylim(1.5e-6, 1.5); ax.set_xlim(0.006, 0.1)
    ax.legend(loc="lower center", bbox_to_anchor=(0.56, 0.0))
    ax.set_xticks([0.007, 0.01, 0.02, 0.05, 0.1]); ax.set_xticklabels(["0.007", "0.01", "0.02", "0.05", "0.1"])
    save(fig, out, "branches.png")


def newton(out, newton_dir, defl_dir, src):
    from newton_kr import load_source
    from kr_solver import KRSolver
    _, _, p, steps, _, _, _ = load_source(src, guess=False)
    A = KRSolver(p, steps).lattice(0.0)
    d = np.load(os.path.join(newton_dir, "newton_state.npz"))
    x = d["C"]
    u = d["eigvecs"][1][0].real
    eig = rows(os.path.join(defl_dir, "eigen.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.4), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    for ax, f, title in ((axs[0], x[0] - x[0].mean(), "exact edge state\n(τ_xx fluctuation)"),
                         (axs[1], u - u.mean(), "its one unstable direction\n(×2.38 per period)")):
        ax.grid(False); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
        v = np.abs(f).max()
        tf = TiledField(ax, (-0.75, 0.75, -0.75, 0.75), cmap=DIVERGING, vmin=-v, vmax=v)
        tf.draw(f, A)
        c = cell_outline(A)
        ax.plot(c[0], c[1], color=INK2, lw=1.2)
        ax.plot(0, 0, "+", color=INK, ms=10, mew=2)
        ax.set_title(title, color=INK, fontsize=14)
    ax = axs[2]
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color=MUTED, lw=1.5)
    re = np.array([float(e["re"]) for e in eig]); im = np.array([float(e["im"]) for e in eig])
    ax.scatter(re, im, s=60, color=BLUE, zorder=3, label="shape changes")
    e = np.exp(kr_lattice("golden").eps_p)
    ax.scatter([e, 1 / e], [0, 0], marker="s", s=70, color=AMBER, zorder=3, label="sliding (symmetry)")
    ax.annotate("unstable:\n2.38", (re[0], 0), xytext=(-10, 30), textcoords="offset points", fontsize=12, ha="center")
    ax.set_aspect("equal"); ax.set_xlim(-1.2, 3.0); ax.set_ylim(-1.4, 1.6)
    ax.set_xlabel("Re μ"); ax.set_ylabel("Im μ")
    ax.set_title("growth factors per period\n(outside the circle: grows)", color=INK, fontsize=14)
    ax.legend(loc="upper right", fontsize=12)
    save(fig, out, "newton.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--newton", required=True)
    ap.add_argument("--newton-defl", required=True)
    ap.add_argument("--edge-src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    planar_extension(a.out); tube(a.out); kr_cell(a.out)
    tongue(a.out, a.data); decay_grow(a.out, a.data); snapshot(a.out, a.data); threshold_map(a.out, a.data)
    transient(a.out, a.data); threshold_law(a.out, a.data); budget(a.out, a.data); stress(a.out, a.data)
    escape(a.out, a.data); bifurcation(a.out); edge_track(a.out, a.data); branches(a.out, a.data)
    newton(a.out, a.newton, a.newton_defl, a.edge_src)


if __name__ == "__main__":
    main()
