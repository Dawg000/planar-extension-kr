"""PRL supplemental figure: how much each numerical check moves the threshold amplitude.

  python prl_sm_validation.py [--out prl_sm_validation.pdf] [--width double] [--height 2.4]

Each point is amp_c(check) / amp_c(reference) at one parameter point, from the threshold
searches listed in VALIDATION_LOG.md (sections 3.1-3.4c and 3.9); the numbers are copied from
there, with the folders in SOURCE below. Brackets are x1.1-1.2 wide, so ratios within about
x1.15 of 1 are indistinguishable. The grey band is the spread of the Z = 50 threshold over
three noise realizations and N = 128, 256 (0.0123-0.0164 about the geometric mean 0.0142).

The cell-size rows change epsilon = D / L_box^2 by x1/4 and x4 (the two are the same
parameter; see VALIDATION_LOG 3.9), so they measure the epsilon dependence of the threshold
as well as any finite-cell effect.
"""

import argparse

import matplotlib.pyplot as plt
import prl_style
from viz_common import INK

# parameter points: (Wi, Wi_R) -> marker
POINTS = {
    (10.0, 0.0667): "o",
    (10.0, 0.0422): "s",
    (10.0, 0.0265): "D",
    (10.0, 0.025): "v",
    (4.64, 0.025): "^",
    (4.64, 0.0125): "<",
    (31.6, 0.0125): ">",
}

# (row label, point, ratio, source)
SOURCE = [
    (r"$N = 256$", (10.0, 0.0667), 0.0164 / 0.0132, "chk_thr_Z50_N_s0"),
    (r"$N = 256$", (10.0, 0.0667), 0.0123 / 0.0132, "chk_thr_Z50_N_s1"),
    (r"$N = 256$", (10.0, 0.0667), 0.0142 / 0.0164, "chk_thr_Z50_N_s2"),
    (r"$N = 256$", (4.64, 0.025), 2.2e-5 / 1.73e-5, "chk_D1e-3_N256_s0 vs z_fixWiR0.025_s0"),
    (r"$N = 256$", (4.64, 0.0125), 2.5e-8 / 1.9e-8, "chk_valley_N256_s0 vs z_fixWiR0.0125_s0"),
    (r"$N = 256$", (4.64, 0.0125), 1.8e-8 / 1.9e-8, "chk_valley_N256_s1"),
    (r"$N = 256$", (4.64, 0.0125), 2.5e-8 / 1.9e-8, "chk_valley_N256_s2"),
    (r"$N = 256$", (31.6, 0.0125), 3.6e-3 / 3.0e-3, "chk_highZ_N256_s0 vs z_fixWiR0.0125_s0"),
    (r"$2\times$ steps per period", (4.64, 0.025), 1.65e-5 / 1.73e-5, "chk_dt2000_s0 vs z_fixWiR0.025_s0"),
    ("silver lattice", (4.64, 0.025), 1.30e-5 / 1.73e-5, "chk_silver_s0 vs z_fixWiR0.025_s0"),
    ("silver lattice", (10.0, 0.025), 6.67e-5 / 6.32e-5, "chk_silver_s0 vs z_fixWiR0.025_s0"),
    ("log-conformation", (10.0, 0.0667), 1.30e-2 / 1.47e-2, "chk_logconfC_s0 vs threshold_map.csv"),
    ("log-conformation", (10.0, 0.0667), 1.39e-2 / 1.47e-2, "chk_logconfC_s1"),
    ("log-conformation", (10.0, 0.0422), 1.35e-3 / 1.47e-3, "chk_logconfC_s0"),
    ("log-conformation", (10.0, 0.0422), 1.61e-3 / 1.47e-3, "chk_logconfC_s1"),
    ("log-conformation", (10.0, 0.0265), 8.5e-5 / 8.8e-5, "chk_logconfC_s0"),
    ("log-conformation", (10.0, 0.0265), 1.01e-4 / 8.8e-5, "chk_logconfC_s1"),
    (r"$L_\mathrm{box} = 1/2$ ($\epsilon\times4$)", (4.64, 0.025), 1.91e-5 / 1.73e-5, "chk_box0.5_s0 vs z_fixWiR0.025_s0"),
    (r"$L_\mathrm{box} = 1/2$ ($\epsilon\times4$)", (10.0, 0.025), 8.06e-5 / 6.32e-5, "chk_box0.5_s0"),
    (r"$L_\mathrm{box} = 2$ ($\epsilon/4$)", (4.64, 0.025), 1.4e-5 / 1.73e-5, "chk_box2_s0 vs z_fixWiR0.025_s0"),
    (r"$L_\mathrm{box} = 2$ ($\epsilon/4$)", (10.0, 0.025), 7.0e-5 / 6.32e-5, "chk_box2_s0"),
    (r"$L_\mathrm{max} = 10$", (10.0, 0.0667), 0.0142 / 0.0132, "chk_Lmax_thr_s0"),
]

SEED_BAND = (0.0123 / 0.0142, 0.0164 / 0.0142)  # chk_thr_Z50_N_s0-s2, both N


def point_label(wi, wir):
    return rf"$\mathrm{{Wi}} = {wi:g}$, $Z = {wi / (3 * wir):.0f}$"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="prl_sm_validation.pdf")
    ap.add_argument("--width", default="double")
    ap.add_argument("--height", type=float, default=2.4)
    args = ap.parse_args(argv)
    prl_style.use()

    rows = list(dict.fromkeys(lab for lab, *_ in SOURCE))  # first-seen order, top to bottom
    fig, ax = plt.subplots(figsize=(prl_style.width(args.width), args.height))
    ax.axvspan(*SEED_BAND, color="0.88", lw=0, zorder=0)
    ax.axvline(1.0, color=INK, lw=0.5, zorder=1)
    seen = set()
    groups = {}  # points sharing a row and a marker are spread vertically
    for i, (lab, pt, *_rest) in enumerate(SOURCE):
        groups.setdefault((lab, pt), []).append(i)
    for i, (lab, pt, ratio, _src) in enumerate(SOURCE):
        members = groups[(lab, pt)]
        dy = 0.12 * (members.index(i) - (len(members) - 1) / 2)
        y = len(rows) - 1 - rows.index(lab) + dy
        ax.plot(ratio, y, ls="none", marker=POINTS[pt], ms=3.6, mfc="white", mec=INK, mew=0.7,
                label=None if pt in seen else point_label(*pt), zorder=3)
        seen.add(pt)
    ax.set_xscale("log")
    ax.set_xlim(0.6, 1.6)
    ticks = [0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows[::-1])
    ax.tick_params(axis="y", which="both", left=False, right=False)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(r"$A_c$(check) / $A_c$(reference)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0,
              handletextpad=0.3, fontsize=6)
    fig.tight_layout(pad=0.3)
    prl_style.save(fig, args.out)


if __name__ == "__main__":
    main()
