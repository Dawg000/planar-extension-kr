"""Newton-Krylov solve for an exact edge state, plus its stability (Arnoldi).

  python newton_kr.py --from edge_464 --out newton_464 [--eigs 30]

What it computes:
  Edge tracking (edge_kr.py) gives a trajectory that hovers near the edge state. This script
  turns that approximate state into an exact one and measures its unstable directions.

  Phi(X) = the state after one KR period (remap included, no stochastic forcing), starting
  at a period boundary. A state that repeats every period solves F(X) = Phi(X) - X = 0.
  The tracked edge state is the first guess. Newton's method improves it:
      solve (J - I) dX = -F(X), then X <- X + dX,     J = dPhi/dX (the Jacobian).
  J is never formed: it has (4 N^2)^2 entries. GMRES only needs products J v, and each one
  is a finite difference (Phi(X + h v) - Phi(X)) / h, i.e. one extra KR period of simulation.
  Each Newton step is a line search on |F| with a cap on the step size (--max-step), so it
  does not jump to the homogeneous state (which also solves F = 0).

  After convergence, Arnoldi iteration (again only J v products) gives the leading
  eigenvalues mu of J, the Floquet multipliers: a perturbation along an eigenvector is
  multiplied by mu every KR period. |mu| > 1 is an unstable direction. rate = ln|mu| / eps_p
  is the growth rate per unit strain, comparable with edge_kr's separation rate. An edge
  state has exactly one unstable direction, apart from translations (below).

  Translations: a shift theta of the pattern in lattice coordinates is a symmetry within a
  period, but the remap maps it to M theta. So the two translation directions of any
  non-uniform state are eigenvectors of J with the eigenvalues of M: e^(+eps_p) and
  e^(-eps_p) (2.618 and 0.382 for the golden lattice, rate exactly +-1 per unit strain).
  These are a drift of the pattern along the stretching axis, not an instability of its
  shape. eigen.csv gives each eigenvector's overlap with the translation directions
  (transl ~ 1: a translation mode).

Outputs in --out:
  newton.csv     one row per Newton step: residual |F| / |X - <X>|, GMRES iterations and
                 residual, step length, line-search factor, rms, Phi evaluations, wall time
  eigen.csv      leading multipliers: Re, Im, |mu|, rate per strain, Ritz residual,
                 translation overlap, deflated (1: translations projected out, the default;
                 then the translation pair e^(+-eps_p) is not listed)
  --eigs-only    recompute eigen.csv for a finished --out (no Newton)
  newton_state.npz   converged state X (C on the grid), multipliers, leading eigenvectors
  config.json, results.csv, series/, fields/  sweep_kr format (case 0, one KR period of the
                 converged state) so viz_sweep / fields_kr / structure_kr work on it
  checkpoint.npz  for --resume

First guess and recentering: a steady pattern sitting off the translation fixed point is not
steady from period to period: its position follows theta -> M theta (the cat map), so
Phi(X) is X shifted, and the rms (which ignores position) still looks steady. Before Newton,
the shift between X and Phi(X) is measured and X is moved to the fixed point
(--no-recenter skips this). At Wi_d = 10, Z = 50 this took the residual from 1.4 to 1.2e-3.

Cost: one Phi = one KR period = steps_per_period solver steps (13 ms each alone at N = 128,
37-79 ms under load, so 15-80 s). A Newton step costs (GMRES iterations + 1-3) Phi.
Measured (Wi_d = 10, Z = 50, N = 128): 2 Newton steps (1 and 7 GMRES iterations) from the
recentered guess, 12 periods, then 30 for Arnoldi: 43 periods, 16 min at 22 s per period
(about 30-60 min under load). Arnoldi now uses central differences by default: 2 periods per
step, so 30 steps cost 60 periods (about 0.5-1.5 h under load). A guess from a shorter or less steady edge track needs more.
It uses one core: run several states side by side.
"""

import argparse
import csv
import dataclasses
import json
import math
import os
import time

import numpy as np

from kr_solver import KRSolver
from sweep_kr import (
    SWEEP_DEFAULTS,
    cast,
    case_params,
    plan_steps,
    save_frames,
    snapshot,
    steady_state,
    velocity_rms,
)


class PeriodMap:
    """Phi on real fields x (4, N, N) at a KR period boundary; counts evaluations."""

    def __init__(self, p, steps):
        self.p, self.steps = p, steps
        self.s = KRSolver(p, steps)
        self.keep = self.s.keep
        self.n1, self.n2 = self.s.n1, self.s.n2
        self.M = self.s.lat.M
        self.eps_p = self.s.lat.eps_p
        self.evals = 0

    def project(self, x):
        """Drop the modes the solver does not resolve (2/3 dealiasing)."""
        h = np.fft.fft2(x)
        h[:, ~self.keep] = 0
        return np.fft.ifft2(h).real

    def __call__(self, x, frames=None, fpp=0):
        s = self.s
        s.Ch = np.fft.fft2(x)
        s.Ch[:, ~self.keep] = 0
        s.t = s.tau = 0.0
        s._step_in_period = 0
        s.remap_loss = []
        if frames is not None:
            frames.append(snapshot(s))
        for k in range(1, self.steps + 1):
            s.step()
            if frames is not None and k < self.steps and k % max(1, self.steps // fpp) == 0:
                frames.append(snapshot(s))
        self.evals += 1
        return np.fft.ifft2(s.Ch).real

    def translations(self, x):
        """d x / d theta_1, d x / d theta_2: shifts in lattice coordinates."""
        h = np.fft.fft2(x)
        h[:, ~self.keep] = 0
        return [np.fft.ifft2(2j * np.pi * n * h).real for n in (self.n1, self.n2)]

    def shift(self, x, theta):
        """x translated by theta (lattice coordinates, fractions of the lattice vectors)."""
        h = np.fft.fft2(x)
        h[:, ~self.keep] = 0
        ph = np.exp(-2j * np.pi * (self.n1 * theta[0] + self.n2 * theta[1]))
        return np.fft.ifft2(h * ph).real


def measure_shift(phi, x, y, iters=4):
    """Shift d (lattice fractions, in [-1/2, 1/2)) with y ~ x shifted by d: the grid shift
    of largest cross-correlation of the fluctuations, refined below the grid spacing by
    Gauss-Newton on |unshift(y, d) - x|. Returns (d, |unshift(y, d) - x| / |x - <x>|)."""
    fx, fy = fluct(x), fluct(y)
    hx, hy = np.fft.fft2(fx[:3]), np.fft.fft2(fy[:3])
    cc = np.fft.ifft2(np.sum(np.conj(hx) * hy, axis=0)).real
    N = x.shape[-1]
    j = np.unravel_index(np.argmax(cc), cc.shape)
    d = np.array([(j[0] + N // 2) % N - N // 2, (j[1] + N // 2) % N - N // 2], float) / N
    for _ in range(iters):
        z = phi.shift(fy, -d)
        G = np.stack([g.ravel() for g in phi.translations(z)], axis=1)
        d -= np.linalg.lstsq(G, (z - fx).ravel(), rcond=None)[0]
    d = (d + 0.5) % 1 - 0.5
    return d, norm(phi.shift(fy, -d) - fx) / norm(fx)


def recenter(phi, x, phix, log):
    """Move a pattern to the fixed point of the translation map theta -> M theta.

    If x is a fixed point x* shifted by theta0, Phi(x) is x* shifted by M theta0, i.e. x
    shifted by delta = (M - I) theta0. M - I has determinant -1 for KR matrices with trace 3
    (golden), so it has an integer inverse and theta0 = (M - I)^-1 delta (mod 1) is unique;
    other lattices are rejected. Returns x shifted by -theta0."""
    A = phi.M - np.eye(2)
    if abs(round(abs(np.linalg.det(A)))) != 1:
        raise SystemExit("recentering needs det(M - I) = +-1 (golden lattice); use --no-recenter")
    delta, rel = measure_shift(phi, x, phix)
    theta0 = (np.linalg.inv(A) @ delta + 0.5) % 1 - 0.5
    log(f"recentering: Phi(X) = X shifted by {np.round(delta, 4)} (shape mismatch after "
        f"unshifting {rel:.2e}), so X sits {np.round(theta0, 4)} lattice units from the "
        "translation fixed point; shifting it there")
    return phi.shift(x, -theta0), delta, theta0, rel


def norm(x):
    return float(np.sqrt(np.vdot(x, x).real))


def fluct(x):
    return x - x.mean(axis=(1, 2), keepdims=True)


def fluct_rms(x):
    """rms of the (xx, xy, yy) fluctuation, as sweep_kr.fluctuation_rms."""
    return float(np.sqrt(np.mean(fluct(x[:3]) ** 2)))


def jvp_factory(phi, x, phix, fd_eps, central=False):
    """v -> J v by finite differences.

    forward (Newton default): (Phi(x + h v) - Phi(x)) / h with h = fd_eps |x|. The step is
      relative to |x| because round-off in Phi is relative to |x|. Its nonlinear error is
      relative to the step over the fluctuation |x - <x>|, i.e. fd_eps |x| / |x - <x>|; that
      is large for weak edge states (|x - <x>| ~ 1e-5 |x| near the onset).
    central: (Phi(x + h v) - Phi(x - h v)) / 2h with h = fd_eps |x - <x>| (or fd_eps |x| for a
      uniform x): nonlinear error ~ fd_eps^2, at two Phi per product. Use it for the
      multipliers: the period map is strongly non-normal, so its eigenvalues are sensitive
      to small errors in J v (use fd_eps ~ 1e-3)."""
    if central:
        ref = norm(fluct(x)) if norm(fluct(x)) > 1e-12 * norm(x) else norm(x)
    else:
        ref = norm(x)
    scale = fd_eps * ref

    def J(v):
        nv = norm(v)
        if nv == 0:
            return np.zeros_like(v)
        h = scale / nv
        if central:
            return (phi(x + h * v) - phi(x - h * v)) / (2 * h)
        return (phi(x + h * v) - phix) / h

    return J


def gmres(A, b, tol, m, log=None):
    """Solve A y = b with y in the Krylov space of b (no restart). Returns (y, iterations,
    relative residual)."""
    beta = norm(b)
    if beta == 0:
        return np.zeros_like(b), 0, 0.0
    V = [b / beta]
    H = np.zeros((m + 1, m))
    res, y = 1.0, np.zeros(0)
    for j in range(m):
        w = A(V[j])
        for _ in range(2):  # modified Gram-Schmidt, twice for orthogonality
            for i in range(j + 1):
                c = np.vdot(V[i], w).real
                H[i, j] += c
                w = w - c * V[i]
        H[j + 1, j] = norm(w)
        e1 = np.zeros(j + 2)
        e1[0] = beta
        y, *_ = np.linalg.lstsq(H[: j + 2, : j + 1], e1, rcond=None)
        res = norm(H[: j + 2, : j + 1] @ y - e1) / beta
        if log:
            log(f"    gmres {j + 1}: residual {res:.2e}")
        if res < tol or H[j + 1, j] < 1e-14 * beta:
            break
        V.append(w / H[j + 1, j])
    k = len(y)
    return sum(y[i] * V[i] for i in range(k)), k, res


def arnoldi(A, v0, m, log=None):
    """Leading eigenvalues of A from m Arnoldi steps. Returns (ritz values, Ritz residual
    estimates, Ritz vectors (complex, unit norm)), sorted by decreasing |value|."""
    V = [v0 / norm(v0)]
    H = np.zeros((m + 1, m))
    for j in range(m):
        w = A(V[j])
        for _ in range(2):
            for i in range(j + 1):
                c = np.vdot(V[i], w).real
                H[i, j] += c
                w = w - c * V[i]
        H[j + 1, j] = norm(w)
        if log:
            log(f"    arnoldi {j + 1}/{m}")
        if H[j + 1, j] < 1e-14:
            m = j + 1
            break
        V.append(w / H[j + 1, j])
    mu, Y = np.linalg.eig(H[:m, :m])
    order = np.argsort(-np.abs(mu))
    mu, Y = mu[order], Y[:, order]
    resid = np.abs(H[m, m - 1] * Y[-1, :])  # |A u - mu u| for each Ritz pair
    vecs = [sum(Y[i, k] * V[i] for i in range(m)) for k in range(m)]
    vecs = [u / np.sqrt(np.vdot(u, u).real) for u in vecs]
    return mu, resid, vecs


def translation_overlap(u, gens):
    """Fraction (0-1) of the complex vector u lying in the span of the real vectors gens."""
    Q, _ = np.linalg.qr(np.stack([g.ravel() for g in gens], axis=1))
    c = Q.T.astype(complex) @ u.ravel()
    return float(np.sqrt(np.sum(np.abs(c) ** 2) / np.vdot(u, u).real))


def load_source(folder, guess=True, overrides=()):
    """Params, steps per period and the first guess (C at a period boundary) of an edge run."""
    cfg = json.load(open(os.path.join(folder, "config.json")))
    if "edge" not in cfg:
        raise SystemExit(f"{folder} is not an edge_kr run (config.json has no 'edge' key)")
    pdict = dict(SWEEP_DEFAULTS, model=cfg["model"], **cfg["fixed"])
    for item in overrides:  # NAME=VALUE, --base only
        k, _, v = item.partition("=")
        pdict[k] = cast(k, v)
    p = dataclasses.replace(case_params(pdict), forcing_amp=0.0)
    if p.log_conformation or p.L_max:
        raise SystemExit("newton_kr needs log_conformation = false and L_max = 0")
    C0 = steady_state(p)
    steps, _ = plan_steps(p, C0, cfg["edge"])
    if not guess:
        return cfg, pdict, p, steps, C0, None, np.nan
    ck = np.load(os.path.join(folder, "checkpoint.npz"), allow_pickle=True)
    lo = ck["lo"].item()
    s = KRSolver(p, steps)
    s.Ch = lo["Ch"].copy()
    s.t, s.tau, s._step_in_period = lo["t"], lo["tau"], lo["k"]
    while s._step_in_period:  # finish the current period
        s.step()
    return cfg, pdict, p, steps, C0, np.fft.ifft2(s.Ch).real, lo["t"] * p.eps_dot


def multipliers(phi, x, phix, args, log):
    """Arnoldi for the leading multipliers of J at the fixed point x; writes eigen.csv.

    With deflation (default) the two translation directions g1, g2 are projected out:
    span{g1, g2} is invariant under J (J maps a shift to the shift times M), so in a basis
    [span{g}, its complement] J is block triangular and (I - P) J (I - P) has exactly the
    other multipliers. This matters when a shape multiplier lies close to e^(+-eps_p), where
    small finite-difference errors otherwise mix the two into spurious complex pairs."""
    uniform = norm(fluct(x)) <= 1e-12 * norm(x)
    eps = args.eig_fd_eps or ((1e-8 if uniform else 1e-3) if args.central else args.fd_eps)
    J = jvp_factory(phi, x, phix, eps, central=args.central)
    gens = phi.translations(x)
    deflate = args.deflate and norm(gens[0]) + norm(gens[1]) > 0  # a uniform x has none
    if deflate:
        Q, _ = np.linalg.qr(np.stack([g.ravel() for g in gens], axis=1))
        proj = lambda v: v - (Q @ (Q.T @ v.ravel())).reshape(v.shape)
    else:
        proj = lambda v: v
    A = (lambda v: proj(J(proj(v)))) if deflate else J
    kind = ("translations projected out" if deflate else "no deflation") + \
        (f", central differences, step {eps:g} x |X{'' if uniform else ' - <X>'}|" if args.central
         else f", forward differences, step {eps:g} x |X|")
    log(f"Arnoldi: {args.eigs} steps ({kind})")
    rng = np.random.default_rng(args.eig_seed)
    v0 = phi.project(rng.standard_normal(x.shape))
    mu, resid, vecs = arnoldi(A, proj(v0), args.eigs)
    rows = [dict(re=m_.real, im=m_.imag, abs=abs(m_),
                 rate_per_strain=math.log(abs(m_)) / phi.eps_p if m_ else -np.inf,
                 ritz_resid=rs, transl=translation_overlap(u, gens) if norm(gens[0]) > 0 else 0.0,
                 deflated=int(deflate), central=int(args.central), fd_eps=eps)
            for m_, rs, u in zip(mu, resid, vecs)]
    with open(os.path.join(args.out, "eigen.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"translation multipliers {'(removed) ' if deflate else 'expected '}at "
        f"{math.exp(phi.eps_p):.4f} and {math.exp(-phi.eps_p):.4f}")
    for e in rows[:8]:
        log(f"  mu = {e['re']:+.4f}{e['im']:+.4f}i  |mu| {e['abs']:.4f}  rate {e['rate_per_strain']:+.3f}/strain"
            f"  resid {e['ritz_resid']:.1e}  translation {e['transl']:.2f}")
    shape = [e for e in rows if e["abs"] > 1 and (deflate or e["transl"] < 0.5)
             and e["ritz_resid"] < 1e-2 * e["abs"]]
    log(f"unstable non-translation directions: {len(shape)}")
    return rows, mu, vecs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", required=True, metavar="EDGE_FOLDER",
                    help="edge_kr output folder (its checkpoint.npz is the first guess)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol", type=float, default=1e-7, help="stop when |F| / |X - <X>| < tol")
    ap.add_argument("--max-newton", type=int, default=12)
    ap.add_argument("--gmres-tol", type=float, default=1e-3, help="relative GMRES residual per Newton step")
    ap.add_argument("--krylov", type=int, default=60, help="most GMRES iterations per Newton step")
    ap.add_argument("--max-step", type=float, default=0.3,
                    help="largest Newton step, relative to |X - <X>|")
    ap.add_argument("--fd-eps", type=float, default=1e-7, help="finite-difference step, relative to |X|")
    ap.add_argument("--no-recenter", action="store_true",
                    help="skip moving the first guess to the translation fixed point")
    ap.add_argument("--eigs", type=int, default=30, help="Arnoldi steps for the multipliers (0: skip)")
    ap.add_argument("--eig-seed", type=int, default=0)
    ap.add_argument("--no-deflate", dest="deflate", action="store_false",
                    help="keep the translation directions in the Arnoldi iteration")
    ap.add_argument("--forward-eigs", dest="central", action="store_false",
                    help="forward differences for the multipliers (default: central, see jvp_factory)")
    ap.add_argument("--eig-fd-eps", type=float, default=None,
                    help="finite-difference step for the multipliers; default with central differences "
                         "1e-3 x |X - <X>| (1e-8 x |X| for the uniform state of --base), else --fd-eps x |X|")
    ap.add_argument("--base", action="store_true",
                    help="multipliers of the homogeneous steady state at the parameters of --from (no Newton)")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="with --base: change a parameter of --from (e.g. --set eps_dot=6.56 --set tau_R=0.0011); "
                         "the numerics of --from are kept and the steps per period are re-planned")
    ap.add_argument("--eigs-only", action="store_true",
                    help="only (re)compute the multipliers of the converged state in --out")
    ap.add_argument("--fields-per-period", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.set and not args.base:
        raise SystemExit("--set only works with --base (a Newton guess belongs to the parameters of --from)")
    cfg, pdict, p, steps, C0, x, strain0 = load_source(args.src, guess=not (args.eigs_only or args.base),
                                                       overrides=args.set)
    phi = PeriodMap(p, steps)
    os.makedirs(args.out, exist_ok=True)
    ck_path = os.path.join(args.out, "checkpoint.npz")
    log_path = os.path.join(args.out, "newton_log.txt")

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    if args.base:
        os.makedirs(args.out, exist_ok=True)
        x = np.broadcast_to(C0[:, None, None], (4, p.N, p.N)).copy()
        log(f"base: homogeneous steady state, Wi_d {p.eps_dot * p.lam:g}, Wi_R {p.eps_dot * p.tau_R:.5g} "
            f"(parameters of {args.src}{', changed: ' + ' '.join(args.set) if args.set else ''}); {steps} steps per period")
        _, mu, vecs = multipliers(phi, x, phi(x), args, log)
        np.savez(os.path.join(args.out, "newton_state.npz"), C=x, residual=0.0, converged=True, mu=mu,
                 eigvecs=np.array(vecs[:4]), steps_per_period=steps)
        return
    if args.eigs_only:
        st = os.path.join(args.out, "newton_state.npz")
        if os.path.exists(st):
            d = dict(np.load(st))
        else:  # run stopped during Arnoldi: the converged state is the last checkpoint
            ck = np.load(ck_path, allow_pickle=True)
            last = list(ck["rows"])[-1]
            if not last["residual"] < args.tol:
                raise SystemExit(f"{args.out}: last Newton residual {last['residual']:.2e} is above "
                                 "--tol; finish Newton first (--resume)")
            d = dict(C=ck["x"], residual=last["residual"], converged=True,
                     steps_per_period=steps)
        x = d["C"]
        log(f"eigs-only: converged state of {args.out}, residual {float(d['residual']):.2e}")
        _, mu, vecs = multipliers(phi, x, phi(x), args, log)
        d.update(mu=mu, eigvecs=np.array(vecs[:4]))
        np.savez(os.path.join(args.out, "newton_state.npz"), **d)
        return

    rows = []
    if args.resume:
        ck = np.load(ck_path, allow_pickle=True)
        x, rows = ck["x"], list(ck["rows"])
        log(f"resuming after Newton step {len(rows) - 1}")
    elif os.path.exists(os.path.join(args.out, "newton.csv")):
        raise SystemExit(f"{args.out} already has a run: use --resume or a new --out")
    else:
        log(f"first guess: edge trajectory of {args.src} at strain {strain0:.2f}, "
            f"rms {fluct_rms(x):.4g}; {steps} steps per KR period")

    def write_rows():
        with open(os.path.join(args.out, "newton.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        np.savez(ck_path, x=x, rows=np.array(rows, dtype=object))

    t0 = time.time()
    phix = phi(x)
    log(f"one KR period took {time.time() - t0:.0f} s")
    if not rows and not args.no_recenter:
        log(f"residual before recentering: {norm(phix - x) / norm(fluct(x)):.3e}")
        x, *_ = recenter(phi, x, phix, log)
        phix = phi(x)
    F = phix - x
    converged = False
    for it in range(len(rows), args.max_newton + 1):
        r = norm(F) / norm(fluct(x))
        row = dict(step=it, residual=r, rms=fluct_rms(x), gmres_iters=0, gmres_res=np.nan,
                   step_rel=0.0, line_factor=np.nan, phi_evals=phi.evals, wall_s=round(time.time() - t0))
        log(f"Newton {it}: |F|/|X-<X>| = {r:.3e}, rms {row['rms']:.5g}")
        if r < args.tol or norm(F) < 1e-12 * norm(x):  # second test: round-off floor
            rows.append(row)
            write_rows()
            converged = True
            break
        if it == args.max_newton:
            rows.append(row)
            write_rows()
            break
        J = jvp_factory(phi, x, phix, args.fd_eps)
        dx, k, gres = gmres(lambda v: J(v) - v, -F, args.gmres_tol, args.krylov, log)
        dx = phi.project(dx)
        cap = args.max_step * norm(fluct(x))
        if norm(dx) > cap:
            dx *= cap / norm(dx)
        for lam in 0.5 ** np.arange(6):
            x_try = x + lam * dx
            phi_try = phi(x_try)
            F_try = phi_try - x_try
            if norm(F_try) < norm(F):
                break
        else:
            rows.append(row)
            write_rows()
            log("line search failed: no step along the Newton direction lowers |F|. The guess "
                "may be too far from a fixed point (track the edge longer), the edge state may not "
                "be steady (periodic or chaotic), or GMRES was not converged (raise --krylov)")
            break
        row.update(gmres_iters=k, gmres_res=gres, step_rel=lam * norm(dx) / norm(fluct(x)),
                   line_factor=lam, phi_evals=phi.evals, wall_s=round(time.time() - t0))
        rows.append(row)
        x, phix, F = x_try, phi_try, F_try
        write_rows()
        log(f"  step {row['step_rel']:.3g} of |X-<X>| (line factor {lam:g}), "
            f"GMRES {k} iterations to {gres:.1e}, {phi.evals} periods so far")

    rms = fluct_rms(x)
    if rms < 1e-3 * rows[0]["rms"]:
        log("WARNING: converged to the homogeneous state, not the edge state")

    eig_rows, mu, vecs = [], np.zeros(0), []
    if args.eigs and converged:
        eig_rows, mu, vecs = multipliers(phi, x, phix, args, log)

    # converged state: one period of fields and series, in sweep_kr format
    frames = []
    phi(x, frames=frames, fpp=args.fields_per_period)
    for sub in ("fields", "series"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    save_frames(os.path.join(args.out, "fields", "case_0000.npz"), frames, p)
    ts = np.array([f[2] for f in frames])
    rms_t = [float(np.sqrt(np.mean(f[0][:3].astype(float) ** 2))) for f in frames]
    vr = [velocity_rms(f[0][:3], f[1], p.G, p.eta_s, p.eps_dot) for f in frames]
    np.savez_compressed(os.path.join(args.out, "series", "case_0000.npz"), t=ts, rms=np.array(rms_t),
                        vrms=np.array(vr), dtxx=np.array([np.abs(f[0][0]).max() for f in frames]),
                        sep=np.zeros(len(ts)))
    nv = min(4, len(vecs))
    np.savez(os.path.join(args.out, "newton_state.npz"), C=x, residual=rows[-1]["residual"],
             converged=converged, mu=mu, eigvecs=np.array(vecs[:nv]), steps_per_period=steps)
    out_cfg = dict(cfg, newton=vars(args))
    json.dump(out_cfg, open(os.path.join(args.out, "config.json"), "w"), indent=2)
    res = dict(case=0, **{k: v for k, v in pdict.items() if k != "model"}, status="newton" if converged else "newton_unconverged",
               residual=rows[-1]["residual"], rms_initial=rows[0]["rms"], rms_final=rms,
               sigma=np.nan, sigma_lam=np.nan, sigma_v_lam=np.nan)
    with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(res))
        w.writeheader()
        w.writerow(res)
    log(f"done: {'converged' if converged else 'NOT converged'}, rms {rows[0]['rms']:.5g} -> {rms:.5g}, "
        f"{phi.evals} KR periods, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
