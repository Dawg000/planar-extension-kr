"""PRL figure: the chain-stretch field of an edge state at several instants of one KR period.

  python prl_edge_frames.py FOLDER [--case 0] [--frames 5] [--span 1] [--start S]
      [--ncols N] [--cbar right|top] [--window 0.75] [--vmax V] [--letters]
      [--width double] [--height H] [--out path.pdf]
      [--spectrum [--inset-size 0.42] [--inset-loc lr] [--inset-kmax K] [--inset-decades 3]]

FOLDER is any run with saved fields: a newton_kr.py result (the exact edge state; its
fields hold exactly one KR period from the converged state, 20 frames by default) or an
edge_kr.py / sweep_kr.py run (then --start picks the period: it begins at the saved frame
nearest strain S; default the first frame).

Panels show delta lambda = lambda - <lambda>, lambda = sqrt(tr C / 3), at K = --frames times
spread over the first --span of a KR period T (each time is the nearest saved frame,
printed):
    --span 1 (default)   t/T = k/K, k = 0 .. K-1 (t/T = 1 is the same state as 0)
    --span F < 1         t/T = 0 .. F inclusive, evenly spaced (e.g. --frames 3 --span 0.5
                         gives 0, 0.25, 0.5)
in physical coordinates, tiled over the periodic copies, with the current KR cell outlined.
All panels share one symmetric colour scale, +-max|delta lambda| over the panels shown
unless --vmax is given; a power of ten goes into the colour-bar label (e.g. 10^2 delta
lambda) when the limit is below 0.01. Axes are in units of the cell side H = sqrt(det A).

Layout: panels run left to right in rows of --ncols (default: all in one row). The colour
bar goes to the right of a single row and across the top of a grid with several rows
(--cbar overrides). --width sets the figure width (col = one PRL column, 3.39 in; double =
7.0 in; or inches). Without --height, square panels fill the width and the height follows;
with --height (inches), panels shrink if needed to fit it and the grid is centred. Writes
PDF + PNG, by default FOLDER/figures/prl_edge_frames.pdf.

--spectrum adds an inset to each panel: the power spectrum |delta lambda_k|^2 of that frame,
drawn at the physical wavevectors k = 2 pi A^-T m of the lattice modes m (so the axes are the
lab-frame k H / 2 pi, and the mode lattice shears with the cell). Colour is log10 of the
power relative to the largest mode over all panels shown, over --inset-decades decades.
--inset-kmax sets the half-width in k H / 2 pi (default: the radius holding 99% of the power
in the panels shown, x1.2, rounded up).
"""

import argparse
import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

import prl_style
from fields_kr import load_frames, stretch_field
from kr_solver import kr_lattice
from viz_common import DIVERGING, INK, TiledField, cell_outline
from viz_sweep import case_params, load_sweep, upsample


def pick_frames(strain, eps_p, start, k, span):
    """Indices of the saved frames nearest the target phases, and the start strain s0."""
    i0 = int(np.argmin(np.abs(strain - start)))
    s0 = strain[i0]
    phases = np.linspace(0, span, k, endpoint=span < 1) if k > 1 else np.zeros(1)
    if strain[-1] < s0 + eps_p * phases[-1] - 1e-9:
        raise SystemExit(
            f"the saved frames end at strain {strain[-1]:.3f}, before t/T = {phases[-1]:.3g} "
            f"(eps_p = {eps_p:.3f}) after strain {s0:.3f}; lower --start or --span"
        )
    return [int(np.argmin(np.abs(strain - (s0 + eps_p * ph)))) for ph in phases], s0


def mode_spectrum(d, A, H):
    """Power |d_m|^2 of a lattice-grid field at every mode m, with the corner coordinates of
    each mode's cell in physical k H / 2 pi (k = 2 pi A^-T m), fftshifted: (KX, KY, P) where
    KX, KY are (N+1, N+1) corner arrays and P is (N, N)."""
    N = d.shape[0]
    P = np.abs(np.fft.fftshift(np.fft.fft2(d))) ** 2 / N**4
    P[N // 2, N // 2] = 0.0  # the mean
    m = np.arange(N + 1) - N // 2 - 0.5  # cell corners in mode-index space
    M1, M2 = np.meshgrid(m, m, indexing="ij")
    B = np.linalg.inv(A).T * H  # k H / 2 pi = H A^-T m
    return B[0, 0] * M1 + B[0, 1] * M2, B[1, 0] * M1 + B[1, 1] * M2, P


def auto_kmax(spectra, frac=0.99):
    """Radius (in k H / 2 pi) holding frac of the power over all panels, x1.2, rounded up."""
    r, w = [], []
    for KX, KY, P in spectra:
        cx = 0.25 * (KX[:-1, :-1] + KX[1:, :-1] + KX[:-1, 1:] + KX[1:, 1:])
        cy = 0.25 * (KY[:-1, :-1] + KY[1:, :-1] + KY[:-1, 1:] + KY[1:, 1:])
        r.append(np.hypot(cx, cy).ravel())
        w.append(P.ravel())
    r, w = np.concatenate(r), np.concatenate(w)
    o = np.argsort(r)
    c = np.cumsum(w[o]) / w.sum()
    k = 1.2 * r[o][np.searchsorted(c, frac)]
    step = 10 ** math.floor(math.log10(k)) / 2
    return math.ceil(k / step) * step


def draw_inset(ax, spec, pmax, kmax, args):
    """Power spectrum inset in one corner of ax, log10(P / pmax) over the last decades."""
    KX, KY, P = spec
    s, pad = args.inset_size, 0.03
    x0 = pad if args.inset_loc[1] == "l" else 1 - pad - s
    y0 = pad if args.inset_loc[0] == "l" else 1 - pad - s
    ins = ax.inset_axes([x0, y0, s, s], zorder=5)
    logp = np.log10(np.maximum(P / pmax, 1e-300))
    ins.pcolormesh(
        KX, KY, logp, cmap="magma", vmin=-args.inset_decades, vmax=0,
        shading="flat", rasterized=True,
    )
    ins.set_facecolor("black")
    ins.set_xlim(-kmax, kmax)
    ins.set_ylim(-kmax, kmax)
    ins.set_aspect("equal")
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_color("white")
        sp.set_linewidth(0.5)
    ins.text(
        0.04, 0.96, rf"$|k|H/2\pi \leq {kmax:g}$", transform=ins.transAxes,
        va="top", ha="left", fontsize=4.5, color="white",
    )


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folder")
    ap.add_argument("--case", type=int, default=0)
    ap.add_argument("--frames", type=int, default=5, help="number of panels")
    ap.add_argument(
        "--span",
        type=float,
        default=1.0,
        help="fraction of the KR period shown (0 < span <= 1)",
    )
    ap.add_argument(
        "--start", type=float, default=0.0, help="strain where the period starts"
    )
    ap.add_argument("--ncols", type=int, help="panels per row (default: all)")
    ap.add_argument(
        "--cbar",
        choices=("right", "top"),
        help="colour-bar position (default: right for one row, else top)",
    )
    ap.add_argument(
        "--window", type=float, default=0.75, help="half-width shown, in cell sides"
    )
    ap.add_argument("--vmax", type=float, help="colour limit for delta lambda")
    ap.add_argument(
        "--letters", action="store_true", help="label the panels (a), (b), ..."
    )
    ap.add_argument("--width", default="double", help="col, double or inches")
    ap.add_argument(
        "--height", type=float, help="figure height in inches (default: fit)"
    )
    ap.add_argument("--out")
    ap.add_argument(
        "--spectrum", action="store_true", help="inset the power spectrum in each panel"
    )
    ap.add_argument(
        "--inset-size", type=float, default=0.42, help="inset side, fraction of panel"
    )
    ap.add_argument(
        "--inset-loc", choices=("lr", "ll", "ur", "ul"), default="lr", help="inset corner"
    )
    ap.add_argument("--inset-kmax", type=float, help="inset half-width in k H / 2 pi")
    ap.add_argument(
        "--inset-decades", type=float, default=3.0, help="decades of power shown"
    )
    args = ap.parse_args(argv)
    if not 0 < args.span <= 1:
        raise SystemExit("--span must satisfy 0 < span <= 1")
    prl_style.use()

    config, rows, _ = load_sweep(args.folder)
    p = case_params(config, rows[args.case])
    eps_p = kr_lattice(p.kr_lattice).eps_p
    fr = load_frames(args.folder, args.case)
    lam = stretch_field(fr, p)
    idx, s0 = pick_frames(fr["strain"], eps_p, args.start, args.frames, args.span)
    fields = [upsample(lam[f] - lam[f].mean()) for f in idx]
    vmax = args.vmax or max(float(np.abs(d).max()) for d in fields)
    phase = [(fr["strain"][f] - s0) / eps_p for f in idx]
    for f, ph, d in zip(idx, phase, fields):
        print(
            f"frame {f}: strain {fr['strain'][f]:.3f}, t/T = {ph:.3f}, "
            f"<lambda> = {lam[f].mean():.4g}, max|delta lambda| = {np.abs(d).max():.3g}"
        )

    H = math.sqrt(abs(np.linalg.det(fr["lattice"][idx[0]])))
    if args.spectrum:
        spectra = [mode_spectrum(lam[f] - lam[f].mean(), fr["lattice"][f], H) for f in idx]
        pmax = max(float(sp[2].max()) for sp in spectra)
        kmax = args.inset_kmax or auto_kmax(spectra)
        print(f"spectrum insets: |k| H / 2 pi <= {kmax:g}, {args.inset_decades:g} decades")
    w = args.window * H
    n = len(idx)
    ncols = min(args.ncols or n, n)
    nrows = math.ceil(n / ncols)
    cbar = args.cbar or ("right" if nrows == 1 else "top")

    # layout in inches
    W = prl_style.width(args.width)
    left, bottom, hgap, vgap = 0.36, 0.34, 0.06, 0.08
    cb_t, cb_gap = 0.07, 0.07  # colour-bar thickness and its gap to the panels
    right = 0.52 if cbar == "right" else 0.08
    top = (
        0.06 if cbar == "right" else 0.06 + cb_t + cb_gap + 0.22
    )  # bar, ticks, label above
    P = (
        W - left - right - (ncols - 1) * hgap
    ) / ncols  # square panels filling the width
    if args.height:
        Pv = (args.height - bottom - top - (nrows - 1) * vgap) / nrows
        if Pv <= 0:
            raise SystemExit(f"--height {args.height} leaves no room for {nrows} rows")
        P = min(P, Pv)
    grid_w = ncols * P + (ncols - 1) * hgap
    grid_h = nrows * P + (nrows - 1) * vgap
    Hfig = args.height or bottom + grid_h + top
    gx = left + (W - left - right - grid_w) / 2  # grid centred in the space it has
    gy = bottom + (Hfig - bottom - top - grid_h) / 2
    fig = plt.figure(figsize=(W, Hfig))
    norm = Normalize(-vmax, vmax)
    unit = FuncFormatter(lambda v, _: f"{v / H:g}".replace("-", "−"))

    for j, (f, ph, d) in enumerate(zip(idx, phase, fields)):
        r, c = divmod(j, ncols)
        x0 = gx + c * (P + hgap)
        y0 = gy + (nrows - 1 - r) * (P + vgap)
        ax = fig.add_axes([x0 / W, y0 / Hfig, P / W, P / Hfig])
        A = fr["lattice"][f]
        TiledField(
            ax, (-w, w, -w, w), cmap=DIVERGING, norm=norm, zorder=1, rasterized=True
        ).draw(d, A)
        ax.plot(*cell_outline(A), "-", color=INK, lw=0.5, zorder=3)
        ax.set_aspect("equal")
        ax.set_xlim(-w, w)
        ax.set_ylim(-w, w)
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_locator(MultipleLocator(0.5 * H))
            a.set_major_formatter(unit)
        if c:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel(r"$y/H$", labelpad=1)
        if j + ncols < n:  # another panel below this one
            ax.tick_params(labelbottom=False)
        label = rf"$t/T = {ph:.2f}$"
        if args.letters:
            label = f"({chr(97 + j)}) " + label
        if args.spectrum:
            draw_inset(ax, spectra[j], pmax, kmax, args)
        ax.text(
            0.04,
            0.96,
            label,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.0),
            zorder=4,
        )
    fig.text(
        (gx + grid_w / 2) / W, (gy - 0.28) / Hfig, r"$x/H$", ha="center", va="bottom"
    )

    if cbar == "right":
        cax = fig.add_axes(
            [(gx + grid_w + cb_gap) / W, gy / Hfig, cb_t / W, grid_h / Hfig]
        )
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING), cax=cax)
        axis = cb.ax.yaxis
    else:
        cax = fig.add_axes(
            [gx / W, (gy + grid_h + cb_gap) / Hfig, grid_w / W, cb_t / Hfig]
        )
        cb = fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING),
            cax=cax,
            orientation="horizontal",
        )
        axis = cb.ax.xaxis
        axis.set_ticks_position("top")
        axis.set_label_position("top")
        axis.set_major_locator(MaxNLocator(5, symmetric=True))
    e = math.floor(
        math.log10(vmax)
    )  # put any power of ten in the label, not beside the bar
    if abs(e) >= 20:
        cb.set_label(rf"$10^{{{-e}}}\,\delta \lambda$", labelpad=2)
    else:
        e = 0
        cb.set_label(r"$\delta \lambda$", labelpad=2)
    axis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v * 10**-e:g}".replace("-", "−"))
    )
    cb.ax.tick_params(direction="in", length=2, width=0.4)
    cb.outline.set_linewidth(0.6)

    out = args.out or os.path.join(args.folder, "figures", "prl_edge_frames.pdf")
    prl_style.save(fig, out)


if __name__ == "__main__":
    main()
