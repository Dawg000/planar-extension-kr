"""Pseudo-arclength continuation of an exact edge state (a fixed point of the KR period map)
in tau_R (as Z = 1/(3 tau_R), tau_d = 1) or eps_dot, through folds.

  python continue_kr.py --from newton_branch_Z50_up_edge_tau_R0.012 --param Z --direction down \\
      --ds 0.05 --out cont_Wi10_edge [--stop 15 40] [--max-points 40] [--eigs 12 --eigs-every 3]

Why: newton_kr.py converges an edge state at one parameter value; stepping the parameter and
re-solving fails at a fold, where the solution branch turns back. Here the parameter is an
unknown too. Each new point solves

    F(x, lam) = Phi(x; lam) - x = 0                        (fixed point of one KR period)
    <x - x_k, t_x>_w + (lam - lam_k) t_lam / s_lam^2 = ds   (arclength step along the tangent)

with Newton-Krylov on the bordered system
    [ J - I    dPhi/dlam ] [dx  ]     [F]
    [ t_x^T_w  t_lam      ] [dlam] = - [N],
J v by forward differences of Phi (as newton_kr.py) and dPhi/dlam by one extra period at
lam + dlam. The metric w measures x by its fluctuation (the spatial mean is slaved to lam
through the base state) relative to |x_0 - <x_0>|, and lam relative to s_lam (--lam-scale,
default lam_0), so ds is a dimensionless step. Tangents are secants of the last two points.
Step control: corrector in <= 2 Newton steps -> ds x 1.5 (up to --ds-max); failure -> ds / 2
from the last point (down to --ds-min).

A fold (turning point) shows as a sign change of dlam/ds; it is logged with the bracketing
values and continuation goes on round it (onto the other branch) for --after-fold points.
--eigs M --eigs-every K runs M Arnoldi steps (newton_kr.multipliers, central differences,
translations deflated) at every K-th point: the number of unstable directions changes by
one at a saddle-node.

What it decides here: the structured (chaotic) state is transient below Z ~ 29 at Wi 10
(lifetime fit). If the edge state persists well below that, the chaotic set disappeared by
colliding with the edge state's basin boundary (boundary crisis) while the edge state lives
on; if instead the edge branch folds back near Z ~ 29, the boundary is a saddle-node.

Steps per period are fixed along the branch (those of --from, or --steps) so that Phi
depends smoothly on lam; lowering Z makes the problem less stiff, raising it more.
Cost per point: about (GMRES iterations + 3) KR periods per Newton step, 2-3 Newton steps:
roughly 20-40 periods (10-50 min at 15-80 s per period); one core.

Outputs in --out: branch.csv (one row per point: lam, Z, tau_R, rms, residual, Newton steps,
dlam/ds, ds, periods, unstable directions), points/point_XXX.npz (state, lam), log.txt;
--resume continues from branch.csv.

Branch switching (--switch BRANCH:POINT): start a new branch at a bifurcation of an existing
one, e.g. where two real multipliers cross 1 together (a symmetry-breaking pitchfork):

  python continue_kr.py --from newton_edge_316_0025 --param Z --switch cont_Wi3.16_edge_down:30 \\
      --switch-eigs 40 --ds 0.05 --out cont_Wi3.16_switch30 [--switch-sign -1] [--switch-mode K]

The state of POINT is re-converged, Arnoldi (--switch-eigs steps) gives the critical direction
phi (default: the real multiplier closest to 1; --switch-mode K picks Ritz vector K, sorted by
|mu|; --switch-angle DEG mixes vectors K and K+1 for a double multiplier), and the first new
point solves F = 0 with the arclength condition <x - x_b, phi> = ds measured along phi alone
(tangent (phi, 0)): at a pitchfork the new branch leaves along phi while the old one leaves
orthogonal to it, so the corrector lands on the new branch. Continuation then goes on from
there as usual. --switch-sign -1 follows the other half of the branch. Choose POINT close to
the bifurcation (multiplier near 1); the Ritz vectors are kept in OUT/switch_vectors.npz and
reused with --switch-vector.
"""

import argparse
import csv
import dataclasses
import json
import math
import os
import time
from types import SimpleNamespace

import numpy as np

from newton_kr import PeriodMap, fluct, fluct_rms, gmres, jvp_factory, multipliers, norm
from sweep_kr import SWEEP_DEFAULTS, case_params, steady_state


def load_newton(folder):
    cfg = json.load(open(os.path.join(folder, "config.json")))
    pdict = dict(SWEEP_DEFAULTS, model=cfg["model"], **cfg["fixed"])
    p = dataclasses.replace(case_params(pdict), forcing_amp=0.0)
    if p.log_conformation or p.L_max:
        raise SystemExit("continuation needs log_conformation = false and L_max = 0")
    d = np.load(os.path.join(folder, "newton_state.npz"))
    return cfg, p, int(d["steps_per_period"]), d["C"], float(d["residual"])


class Branch:
    """Phi as a function of the continuation parameter lam (Z or eps_dot)."""

    def __init__(self, p0, steps, param):
        self.p0, self.steps, self.param = p0, steps, param
        self._maps = {}
        self.evals = 0

    def params(self, lam):
        if self.param == "Z":
            return dataclasses.replace(self.p0, tau_R=1.0 / (3.0 * lam))
        return dataclasses.replace(self.p0, **{self.param: lam})

    def phi(self, lam):
        key = round(float(lam), 12)
        if key not in self._maps:
            if len(self._maps) > 4:  # keep a few solvers (each holds N x N work arrays)
                self._maps.pop(next(iter(self._maps)))
            self._maps[key] = PeriodMap(self.params(lam), self.steps)
        return self._maps[key]

    def __call__(self, x, lam):
        m = self.phi(lam)
        before = m.evals
        y = m(x)
        self.evals += m.evals - before
        return y

    def lam_of(self, p):
        return 1.0 / (3.0 * p.tau_R) if self.param == "Z" else getattr(p, self.param)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", required=True, help="newton_kr.py output (converged edge state)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--param", default="Z", help="Z (tau_R = 1/(3Z)) or a parameter name such as eps_dot")
    ap.add_argument("--direction", choices=("up", "down"), default="down",
                    help="first step increases or decreases the parameter")
    ap.add_argument("--first-step", type=float, default=None,
                    help="size of the first (natural-parameter) step in lam (default 2%% of lam_0)")
    ap.add_argument("--ds", type=float, default=0.05, help="arclength step (dimensionless, see the metric)")
    ap.add_argument("--ds-min", type=float, default=0.005)
    ap.add_argument("--ds-max", type=float, default=0.2)
    ap.add_argument("--lam-scale", type=float, default=None, help="s_lam (default lam_0)")
    ap.add_argument("--stop", nargs=2, type=float, default=None, metavar=("LO", "HI"),
                    help="stop when lam leaves [LO, HI]")
    ap.add_argument("--max-points", type=int, default=40)
    ap.add_argument("--after-fold", type=int, default=4, help="points to follow past a fold, then stop")
    ap.add_argument("--min-rms", type=float, default=1e-5, help="stop if the state merges with the homogeneous one")
    ap.add_argument("--tol", type=float, default=1e-7, help="|F| / |x - <x>|")
    ap.add_argument("--max-newton", type=int, default=6)
    ap.add_argument("--gmres-tol", type=float, default=1e-3)
    ap.add_argument("--krylov", type=int, default=60)
    ap.add_argument("--max-step", type=float, default=0.3, help="largest corrector step in the metric")
    ap.add_argument("--fd-eps", type=float, default=1e-7)
    ap.add_argument("--dlam-rel", type=float, default=1e-4, help="finite-difference step for dPhi/dlam, relative")
    ap.add_argument("--steps", type=int, default=None, help="steps per KR period (default: those of --from)")
    ap.add_argument("--eigs", type=int, default=0, help="Arnoldi steps at monitored points (0: none)")
    ap.add_argument("--eigs-every", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--rescale", action="store_true",
                    help="measure the state by |x - <x>| of the latest point (not of the first): keeps ds meaningful "
                         "when the state grows or shrinks a lot along the branch (e.g. an edge state from near onset)")
    ap.add_argument("--eigs-only", metavar="POINTS",
                    help="only run Arnoldi (--eigs steps, default 40) at the listed points of --out, e.g. 4,5,6")
    ap.add_argument("--switch", metavar="BRANCH:POINT",
                    help="branch switching: start a new branch from POINT of the continuation folder BRANCH")
    ap.add_argument("--switch-eigs", type=int, default=40, help="Arnoldi steps for the critical direction")
    ap.add_argument("--switch-mode", type=int, default=None,
                    help="Ritz vector to follow (sorted by |mu|; default: the real multiplier closest to 1)")
    ap.add_argument("--switch-angle", type=float, default=None,
                    help="degrees: follow cos(a) v_K + sin(a) v_K+1 (for a double multiplier)")
    ap.add_argument("--switch-sign", type=float, default=1.0, choices=(1.0, -1.0), help="which half of the new branch")
    ap.add_argument("--switch-ds", type=float, default=None, help="arclength of the first step off the branch (default --ds)")
    ap.add_argument("--switch-vector", help="switch_vectors.npz from an earlier run (skips the Arnoldi)")
    args = ap.parse_args()

    cfg, p0, steps0, x0, res0 = load_newton(args.src)
    steps = args.steps or steps0
    br = Branch(p0, steps, args.param)
    lam0 = br.lam_of(p0)
    s_lam = args.lam_scale or abs(lam0)
    S = {"X": norm(fluct(x0))}  # fluctuation scale of the metric (updated per point with --rescale)
    os.makedirs(os.path.join(args.out, "points"), exist_ok=True)
    log_path = os.path.join(args.out, "log.txt")
    csv_path = os.path.join(args.out, "branch.csv")

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    def dist(dx, dlam):
        """Length in the metric: fluctuation of dx over S["X"], dlam over s_lam."""
        return math.sqrt((norm(fluct(dx)) / S["X"]) ** 2 + (dlam / s_lam) ** 2)

    def tau_of(lam):
        return 1.0 / (3.0 * lam) if args.param == "Z" else p0.tau_R

    pts, rows = [], []

    def save_point(x, lam, info):
        k = len(pts)
        np.savez(os.path.join(args.out, "points", f"point_{k:03d}.npz"), C=x, lam=lam)
        pts.append((x, lam))
        row = dict(point=k, lam=lam, Z=lam if args.param == "Z" else 1 / (3 * p0.tau_R),
                   tau_R=tau_of(lam), rms=fluct_rms(x), **info, periods=br.evals)
        rows.append(row)
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        log(f"point {k}: {args.param} = {lam:.6g}, rms {row['rms']:.5g}, residual {info.get('residual', np.nan):.2e}, "
            f"dlam/ds {info.get('dlam_ds', np.nan):+.3g}, {br.evals} periods")

    def newton_fixed(x, lam):
        """Natural-parameter Newton at fixed lam (first two points). Returns (x, residual, steps)."""
        phix = br(x, lam)
        F = phix - x
        for it in range(args.max_newton + 1):
            r = norm(F) / norm(fluct(x))
            log(f"  Newton {it} at {args.param} = {lam:.6g}: |F|/|x-<x>| = {r:.3e}, rms {fluct_rms(x):.5g}")
            if r < args.tol:
                return x, r, it
            if it == args.max_newton:
                break
            m = br.phi(lam)
            J = jvp_factory(lambda v: br(v, lam), x, phix, args.fd_eps)
            dx, k, gres = gmres(lambda v: J(v) - v, -F, args.gmres_tol, args.krylov)
            dx = m.project(dx)
            cap = args.max_step * norm(fluct(x))
            if norm(dx) > cap:
                dx *= cap / norm(dx)
            for a in 0.5 ** np.arange(6):
                xt = x + a * dx
                pt = br(xt, lam)
                if norm(pt - xt) < norm(F):
                    break
            else:
                return x, r, -1
            x, phix, F = xt, pt, pt - xt
        return x, norm(F) / norm(fluct(x)), -1

    def corrector(xp, lp, xk, lk, tx, tl, ds):
        """Newton on the bordered system from the predictor (xp, lp). tx, tl: unit tangent in
        the metric (tx a field in units of S["X"], tl in units of s_lam)."""
        x, lam = xp.copy(), lp
        nn = x.size
        for it in range(args.max_newton + 1):
            phix = br(x, lam)
            F = phix - x
            Nres = float(np.vdot(fluct(x - xk), tx).real) / S["X"] + (lam - lk) / s_lam * tl - ds
            r = norm(F) / norm(fluct(x))
            log(f"  corrector {it}: |F|/|x-<x>| = {r:.3e}, arclength residual {Nres:+.2e}, {args.param} = {lam:.6g}")
            if r < args.tol and abs(Nres) < 1e-3 * ds:
                return x, lam, r, it
            if it == args.max_newton:
                return None
            # dPhi/dlam by one extra period
            dl = args.dlam_rel * abs(lam)
            Fl = (br(x, lam + dl) - phix) / dl
            J = jvp_factory(lambda v: br(v, lam), x, phix, args.fd_eps)
            m = br.phi(lam)

            def A(v):  # v = [u (field / S["X"]), w (dlam / s_lam)] packed
                u = v[:nn].reshape(x.shape)
                w = v[nn]
                top = (J(u) - u) + Fl * (s_lam / S["X"]) * w if norm(u) > 0 else Fl * (s_lam / S["X"]) * w
                bot = float(np.vdot(fluct(u), tx).real) + tl * w
                return np.concatenate([top.ravel(), [bot]])

            rhs = -np.concatenate([(F / S["X"]).ravel(), [Nres]])
            sol, k, gres = gmres(A, rhs, args.gmres_tol, args.krylov)
            u, w = sol[:nn].reshape(x.shape), sol[nn]
            u = m.project(u)
            step = math.sqrt(norm(fluct(u)) ** 2 + w ** 2)
            if step > args.max_step:
                u, w = u * args.max_step / step, w * args.max_step / step
            # line search on |F| / S["X"] and the arclength residual together
            def merit(xx, ll):
                ff = br(xx, ll) - xx
                nr = float(np.vdot(fluct(xx - xk), tx).real) / S["X"] + (ll - lk) / s_lam * tl - ds
                return math.sqrt((norm(ff) / S["X"]) ** 2 + nr ** 2)
            m0 = math.sqrt((norm(F) / S["X"]) ** 2 + Nres ** 2)
            for a in 0.5 ** np.arange(5):
                xt, lt = x + a * S["X"] * u, lam + a * s_lam * w
                if merit(xt, lt) < m0:
                    break
            else:
                log("  line search failed")
                return None
            log(f"    GMRES {k} iterations to {gres:.1e}; step {a * step:.3g} (line factor {a:g})")
            x, lam = xt, lt
        return None

    def monitor(x, lam):
        if not args.eigs or (len(pts) - 1) % args.eigs_every:
            return np.nan
        sub = os.path.join(args.out, "points", f"eig_{len(pts) - 1:03d}")
        os.makedirs(sub, exist_ok=True)
        ns = SimpleNamespace(eig_fd_eps=None, central=True, fd_eps=args.fd_eps, deflate=True, eigs=args.eigs,
                             eig_seed=0, out=sub)
        m = br.phi(lam)
        rows_e, *_ = multipliers(m, x, br(x, lam), ns, log)
        return sum(1 for e in rows_e if e["abs"] > 1 and e["ritz_resid"] < 1e-2 * e["abs"])

    t0 = time.time()
    if args.eigs_only:
        m_eig = args.eigs or 40
        for k in [int(v) for v in args.eigs_only.split(",")]:
            d = np.load(os.path.join(args.out, "points", f"point_{k:03d}.npz"))
            x, lam = d["C"], float(d["lam"])
            sub = os.path.join(args.out, "points", f"eig_{k:03d}_m{m_eig}")
            os.makedirs(sub, exist_ok=True)
            log(f"eigs-only: point {k} ({args.param} = {lam:.6g}, rms {fluct_rms(x):.5g}), {m_eig} Arnoldi steps")
            ns = SimpleNamespace(eig_fd_eps=None, central=True, fd_eps=args.fd_eps, deflate=True, eigs=m_eig,
                                 eig_seed=0, out=sub)
            multipliers(br.phi(lam), x, br(x, lam), ns, log)
        return
    if args.resume and os.path.exists(csv_path):
        old = list(csv.DictReader(open(csv_path)))
        for r in old:
            d = np.load(os.path.join(args.out, "points", f"point_{int(r['point']):03d}.npz"))
            pts.append((d["C"], float(d["lam"])))
            rows.append({k: (float(v) if v not in ("", "nan") else np.nan) if k != "point" else int(v)
                         for k, v in r.items()})
        if args.rescale:
            S["X"] = norm(fluct(pts[-1][0]))
        log(f"resuming after point {len(pts) - 1} ({args.param} = {pts[-1][1]:.6g})")
    elif args.switch:
        bdir, _, kp = args.switch.rpartition(":")
        d = np.load(os.path.join(bdir, "points", f"point_{int(kp):03d}.npz"))
        xb, lb = d["C"].astype(float), float(d["lam"])
        log(f"branch switching from {bdir} point {kp} ({args.param} = {lb:.6g}, rms {fluct_rms(xb):.5g}); "
            f"{steps} steps per period")
        xb, rb, itb = newton_fixed(xb, lb)
        if itb < 0:
            raise SystemExit("the state at the switching point does not converge at its own parameter value")
        S["X"] = norm(fluct(xb))
        m = br.phi(lb)
        if args.switch_vector:
            sv = np.load(args.switch_vector)
            mus, V = sv["mu"], sv["vecs"]
            log(f"critical directions from {args.switch_vector}")
        else:
            sub = os.path.join(args.out, "switch_eigs")
            os.makedirs(sub, exist_ok=True)
            ns = SimpleNamespace(eig_fd_eps=None, central=True, fd_eps=args.fd_eps, deflate=True,
                                 eigs=args.switch_eigs, eig_seed=0, out=sub)
            _, mus, V = multipliers(m, xb, br(xb, lb), ns, log)
            mus, V = np.asarray(mus), np.asarray(V)
            np.savez(os.path.join(args.out, "switch_vectors.npz"), mu=mus, vecs=V, lam=lb)
        if args.switch_mode is None:
            real = [i for i, mu in enumerate(mus) if abs(mu.imag) <= 1e-8 * max(1.0, abs(mu))]
            if not real:
                raise SystemExit("no real multiplier among the Ritz values: give --switch-mode")
            kk = min(real, key=lambda i: abs(abs(mus[i]) - 1.0))
        else:
            kk = args.switch_mode

        def real_vec(i):
            u = np.asarray(V[i]).reshape(xb.shape)
            u = u * np.exp(-0.5j * np.angle(np.sum(u * u)))  # rotate the phase so u is as real as possible
            return u.real

        phi_v = real_vec(kk)
        if args.switch_angle is not None:
            a = math.radians(args.switch_angle)
            v2 = real_vec(kk + 1)
            phi_v = math.cos(a) * phi_v / norm(phi_v) + math.sin(a) * v2 / norm(v2)
            log(f"switch direction: cos({args.switch_angle:g}) v{kk} + sin({args.switch_angle:g}) v{kk + 1}, "
                f"mu = {complex(mus[kk]):.4f}, {complex(mus[kk + 1]):.4f}")
        else:
            log(f"switch direction: Ritz vector {kk}, mu = {complex(mus[kk]):.4f}")
        phi_v = fluct(m.project(phi_v))
        # remove the old branch's own direction (from its neighbouring points), so that the arclength
        # condition along phi cannot be met by sliding along the old branch
        nb = [os.path.join(bdir, "points", f"point_{int(kp) + j:03d}.npz") for j in (-1, 1)]
        nb = [np.load(f)["C"].astype(float) for f in nb if os.path.exists(f)]
        if len(nb) == 2:
            t_old = fluct(nb[1] - nb[0])
            t_old = t_old / norm(t_old)
            c = float(np.vdot(t_old, phi_v).real) / norm(phi_v)
            phi_v = phi_v - float(np.vdot(t_old, phi_v).real) * t_old
            log(f"switch direction made orthogonal to the old branch (overlap was {c:+.3f})")
        tx = args.switch_sign * phi_v / norm(phi_v)
        save_point(xb, lb, dict(residual=rb, newton=itb, dlam_ds=np.nan, ds=0.0, unstable=np.nan))
        ds1 = args.switch_ds or args.ds
        res = None
        while ds1 >= args.ds_min:
            res = corrector(xb + ds1 * S["X"] * tx, lb, xb, lb, tx, 0.0, ds1)
            if res is not None:
                break
            ds1 /= 2
            log(f"  corrector failed off the branch: ds -> {ds1:.3g}")
        if res is None:
            raise SystemExit("no fixed point found along the switch direction")
        x1, l1, r1, it1 = res
        off = float(np.vdot(fluct(x1 - xb), tx).real) / norm(fluct(x1 - xb))
        log(f"first point off the branch: {args.param} = {l1:.6g}, rms {fluct_rms(x1):.5g}, "
            f"share of the step along the switch direction {off:.3f}")
        save_point(x1, l1, dict(residual=r1, newton=it1, dlam_ds=0.0, ds=ds1, unstable=np.nan))
        rows[-1]["unstable"] = monitor(x1, l1)
        if args.rescale:
            S["X"] = norm(fluct(x1))
    else:
        log(f"continuation of {args.src} in {args.param} from {lam0:.6g} ({args.direction}); "
            f"{steps} steps per period; |x0 - <x0>| = {S['X']:.4g}, s_lam = {s_lam:.4g}")
        x, r, it = newton_fixed(x0, lam0)
        if it < 0:
            raise SystemExit("the starting state does not converge at its own parameter value")
        save_point(x, lam0, dict(residual=r, newton=it, dlam_ds=np.nan, ds=0.0, unstable=np.nan))
        rows[-1]["unstable"] = monitor(x, lam0)
        h = args.first_step or 0.02 * abs(lam0)
        lam1 = lam0 + (h if args.direction == "up" else -h)
        # first guess at lam1: shift the uniform part by the change of the homogeneous base state, which
        # for a weak (near-onset) state is far larger than its fluctuation and would otherwise make
        # Newton crawl under its step cap
        try:
            dC0 = np.asarray(steady_state(br.params(lam1))) - np.asarray(steady_state(br.params(lam0)))
            x1g = x + dC0[:, None, None]
            log(f"first guess at {args.param} = {lam1:.6g}: base state shifted by {np.round(dC0, 6)}")
        except Exception as exc:  # toy problems and other models without a steady_state
            x1g = x
            log(f"first guess at {args.param} = {lam1:.6g}: base-state shift unavailable ({type(exc).__name__})")
        x1, r1, it1 = newton_fixed(x1g, lam1)
        if it1 < 0:
            raise SystemExit(f"no converged state at {args.param} = {lam1:.6g}: use a smaller --first-step")
        save_point(x1, lam1, dict(residual=r1, newton=it1, dlam_ds=np.nan, ds=dist(x1 - x, lam1 - lam0),
                                  unstable=np.nan))
        if args.rescale:
            S["X"] = norm(fluct(x1))

    ds = args.ds
    folds, after = [], None
    prev_sign = None
    # the first secant after a switch runs from the old branch to the new one: its dlam/ds says
    # nothing about the new branch, so it is not used for fold detection
    skip_sign = bool(args.switch) and len(pts) == 2
    while len(pts) < args.max_points:
        (xa, la), (xb, lb) = pts[-2], pts[-1]
        L = dist(xb - xa, lb - la)
        tx = fluct(xb - xa) / S["X"] / L   # unit tangent (field part, in units of S["X"])
        tl = (lb - la) / s_lam / L
        sign = np.sign(tl)
        if skip_sign:
            sign, skip_sign = None, False
        if prev_sign is not None and sign is not None and sign != prev_sign and sign != 0:
            folds.append((la, lb))
            log(f"FOLD: d{args.param}/ds changed sign between {args.param} = {la:.6g} and {lb:.6g} "
                f"(rms {fluct_rms(xa):.4g} -> {fluct_rms(xb):.4g})")
            after = 0
        prev_sign = sign
        res = None
        while ds >= args.ds_min:
            # predictor along the secant (its length in the metric is ds)
            xp = xb + (ds / L) * (xb - xa)
            lp = lb + (ds / L) * (lb - la)
            res = corrector(xp, lp, xb, lb, tx, tl, ds)
            if res is not None:
                break
            ds /= 2
            log(f"  corrector failed: ds -> {ds:.3g}")
        if res is None:
            log("stopping: corrector fails at the smallest step")
            break
        x, lam, r, it = res
        save_point(x, lam, dict(residual=r, newton=it, dlam_ds=tl, ds=ds, unstable=np.nan))
        rows[-1]["unstable"] = monitor(x, lam)
        if args.rescale:
            S["X"] = norm(fluct(x))
        if it <= 2:
            ds = min(ds * 1.5, args.ds_max)
        if after is not None:
            after += 1
            if after >= args.after_fold:
                log(f"stopping: {args.after_fold} points past the fold")
                break
        if args.stop and not (args.stop[0] <= lam <= args.stop[1]):
            log(f"stopping: {args.param} = {lam:.6g} left {args.stop}")
            break
        if fluct_rms(x) < args.min_rms:
            log("stopping: the state has merged with the homogeneous one")
            break
    log(f"done: {len(pts)} points, folds at {[(round(a, 4), round(b, 4)) for a, b in folds] or 'none'}, "
        f"{br.evals} periods, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
