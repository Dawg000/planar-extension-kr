"""Stripe tilt from the spectrum and from the autocorrelation, on the same frames.
Tilt phi = angle of the stripe direction from the extension axis (stripes are normal to k),
folded onto [0, 90] by the x -> -x mirror symmetry."""
import sys, math, json, numpy as np
sys.path.insert(0, sys.argv[1])
from viz_sweep import load_sweep, case_params
from fields_kr import load_frames, field_frames
from fourier_kr import frame_power
import structure_kr as S

def tilt_hist(phi, w, edges):
    h = np.histogram(phi, edges, weights=w)[0]
    return h

def smooth_peak(cen, h, sig=1.5):
    d = cen[1] - cen[0]; k = np.arange(-4 * sig, 4 * sig + d, d)
    g = np.exp(-0.5 * (k / sig) ** 2); hs = np.convolve(h, g / g.sum(), "same")
    i = int(np.argmax(hs)); return float(cen[i]), hs

out = {}
for folder in sys.argv[2:]:
    name = folder.rstrip("/").split("/")[-1]
    config, rows, _ = load_sweep(folder); p = case_params(config, rows[0])
    fr = load_frames(folder, 0); e = fr["strain"]; sel = e >= 0.5 * e[-1] - 1e-9
    F = field_frames(fr, p, "stretch")[sel]; Ls = fr["lattice"][sel]
    lD = math.sqrt(p.D / p.eps_dot); L = math.sqrt(abs(np.linalg.det(Ls[0])))
    edges = np.arange(0, 90.5, 1.0); cen = 0.5 * (edges[1:] + edges[:-1])
    bands = [(0, 0.15), (0.15, 0.3), (0.3, 0.6), (0.6, 1.2), (1.2, 2.4), (0, 99)]
    H = {b: np.zeros(len(cen)) for b in bands}
    for f, A in zip(F, Ls):
        kx, ky, P = frame_power(f, A); P = P / P.sum()
        kl = np.hypot(kx, ky) * lD
        th = np.degrees(np.arctan2(ky, kx))            # wavevector angle
        phi = np.abs((th - 90 + 90) % 180 - 90)          # stripe tilt, folded to [0, 90]
        for b in bands:
            m = (kl >= b[0]) & (kl < b[1]); H[b] += tilt_hist(phi[m], P[m], edges)
    res = {"lD": lD, "L": L, "spectrum": {}}
    for b in bands:
        pk, hs = smooth_peak(cen, H[b])
        w = H[b] / H[b].sum(); med = float(np.interp(0.5, np.cumsum(w), cen))
        res["spectrum"][f"{b[0]}-{b[1]}"] = dict(peak=pk, median=med, frac=float(H[b].sum() / len(F)))
    # wavevector-angle histogram the way the PRL inset bins it (36 bins of 5 deg over 0-180)
    th_all = np.zeros(36)
    for f, A in zip(F, Ls):
        kx, ky, P = frame_power(f, A); P = P / P.sum()
        th_all += np.histogram(np.degrees(np.arctan2(ky, kx)) % 180, np.linspace(0, 180, 37), weights=P)[0]
    res["inset_bins_5deg"] = [round(float(v / len(F)), 4) for v in th_all]
    # autocorrelation ridge tilt vs radius
    hw = min(0.6 * L, 0.5 * L); h = L / 256
    cenr, C = S.physical_acf(F[::2], Ls[::2], half_width=hw, h=h)
    RX, RY = np.meshgrid(cenr, cenr, indexing="ij"); R = np.hypot(RX, RY)
    phiC = np.abs((np.degrees(np.arctan2(RY, RX)) + 90) % 180 - 90)
    rings = {}
    for r0 in np.array([1, 2, 4, 8, 16, 32, 64]) * lD:
        if r0 * 1.25 > hw: break
        on = (R >= r0 / 1.25) & (R <= r0 * 1.25) & np.isfinite(C)
        prof = np.array([C[on][(phiC[on] >= a) & (phiC[on] < a + 1)].mean() if np.any((phiC[on] >= a) & (phiC[on] < a + 1)) else np.nan for a in range(90)])
        prof = np.nan_to_num(prof, nan=-1)
        pk, _ = smooth_peak(np.arange(90) + 0.5, prof, sig=1.5)
        rings[f"{r0 / lD:.0f}"] = dict(r=float(r0), tilt=pk, C=float(prof.max()))
    res["acf_ridge"] = rings
    out[name] = res
    print("##", name, f"lD={lD:.4g} L={L}")
    for k, v in res["spectrum"].items(): print(f"   spectrum |k|lD {k}: peak {v['peak']:.1f}, median {v['median']:.1f}, power frac {v['frac']:.2f}")
    print("   inset bins (deg, 5-deg bins):", " ".join(f"{5*i}-{5*i+5}:{x:.3f}" for i, x in enumerate(res["inset_bins_5deg"]) if 55 <= 5 * i <= 120))
    for k, v in rings.items(): print(f"   acf ridge r = {k} lD ({v['r']:.3g}): tilt {v['tilt']:.1f} deg, C {v['C']:.3f}")
json.dump(out, open("/home/claude/angle/angles.json", "w"), indent=1)
