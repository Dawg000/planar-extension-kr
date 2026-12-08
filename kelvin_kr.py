"""Non-modal (transient) linear growth of perturbations of the homogeneous state in planar
extension, mode by mode ("Kelvin modes"), for the models in kr_solver.py.

About a spatially uniform base state C0, a Fourier mode c exp(i k.x) of the conformation
perturbation stays a single mode: its wavevector is carried by the base flow,
k(t) = (kx0 e^(-eps_dot t), ky0 e^(eps_dot t)), and its amplitude obeys a 4x4 linear ODE

    dc/dt = UC(c, kappa0) + UC(C0, kappa'(c)) + J_relax(C0) c - D |k(t)|^2 c,

with kappa0 = diag(eps_dot, -eps_dot), kappa' = i k v^T the perturbation velocity gradient,
and v = P(k) (i k . G c) / (eta_s |k|^2) the Stokes velocity (the same formula as
kr_solver.stokes_velocity_hat). The KR remap only relabels which lattice point a physical
wavevector sits on, so it drops out of this problem; the solver's 2/3 dealiasing does not
(modes that leave the dealiased set are dropped at a remap), which matters only for modes
with large |k| that diffusion has already damped.

Everything here is for non-log conformation and L_max = 0 (the standard runs), where the
solver's stress is C itself. J_relax is the Jacobian of kr_solver.relaxation at C0, taken
by complex step (exact to round-off).

Two gains, both of the rms of the (xx, xy, yy) components, the quantity sweep_kr records:
  * noise gain Gamma(t): the expected rms(t)/rms(0) for the solver's initial noise
    (independent unit-variance noise in xx, xy, yy, zz = 0, Gaussian-filtered with width
    ell, here the 'relaxation' length sqrt(D lam)), on the lattice modes of an N-point cell.
    Its maximum over t is the G_max of gain_map.py.
  * optimal gain G_opt(T): the largest amplification over all perturbations (xx, xy, yy
    components, zz = 0) of any single wavevector, max over initial orientation and size of
    the largest singular value of the 3x3 propagator block. Its maximum over T is the
    best-case transient amplification, independent of the perturbation shape.

Usage (library):  from kelvin_kr import Kelvin
    kv = Kelvin(Params("rolie_poly", eps_dot=10, tau_R=1/150, beta=0.045, eta_s=1e-3, D=1e-3))
    kv.noise_gain(strain=3, N=128)     -> (strain array, Gamma(t))
    kv.optimal_gain(strain=3)          -> dict with G_opt(T), best angle, best |k0|
"""

import math

import numpy as np
from scipy.linalg import expm
from scipy.optimize import fsolve

from kr_solver import (KRSolver, Params, XX, XY, YY, ZZ, homogeneous_rhs, relaxation,
                       to_host, upper_convected)


def base_state(p):
    """Steady homogeneous conformation C0 (xx, xy, yy, zz) in planar extension."""
    if p.log_conformation or p.L_max:
        raise ValueError("kelvin_kr assumes non-log conformation and L_max = 0")
    # march the 0D ODE close to steady state, then polish with a root solve
    C = np.array([1.0, 0.0, 1.0, 1.0])
    rate = max(1 / p.lam, 2 / p.tau_R if p.model == "rolie_poly" else 0, p.eps_dot)
    dt = 0.05 / rate
    for _ in range(int(50 * rate / min(1 / p.lam, p.eps_dot) / 0.05) + 1):
        C = C + dt * homogeneous_rhs(C, p)
        C[XY] = 0.0
    sol = fsolve(lambda c: homogeneous_rhs(c, p), C, xtol=1e-13)
    sol[XY] = 0.0
    if np.max(np.abs(homogeneous_rhs(sol, p))) > 1e-8 * np.max(np.abs(sol)):
        raise RuntimeError("no steady homogeneous state found")
    return sol


def relaxation_jacobian(C0, p, h=1e-30):
    """d relaxation / dC at C0 (4x4), by complex step."""
    J = np.zeros((4, 4))
    for j in range(4):
        dC = np.zeros(4, complex)
        dC[j] = 1j * h
        J[:, j] = relaxation((C0 + dC).astype(complex), p).imag / h
    return J


class Kelvin:
    def __init__(self, p: Params):
        self.p = p
        self.C0 = base_state(p)
        self.J = relaxation_jacobian(self.C0, p)
        ed = p.eps_dot
        # A0[:, j] = UC(e_j, kappa0), column by column (upper_convected is linear in C)
        self.A0 = np.stack([upper_convected(e, (ed, 0.0, 0.0, -ed)) for e in np.eye(4)], axis=1)

    def generator(self, kx, ky):
        """Batch of 4x4 generators M (shape (M, 4, 4)) for wavevectors kx, ky (diffusion
        excluded; it is applied exactly as a scalar factor)."""
        p, C0 = self.p, self.C0
        kx, ky = np.atleast_1d(kx).astype(float), np.atleast_1d(ky).astype(float)
        k2 = kx**2 + ky**2
        M = np.broadcast_to(self.A0 + self.J, (kx.size, 4, 4)).astype(complex).copy()
        # feedback: column j = UC(C0, kappa'(e_j))
        # feedback through the velocity of each stress component (zz exerts no force)
        for jj, (ex, exy, ey) in zip((XX, XY, YY), ((1, 0, 0), (0, 1, 0), (0, 0, 1))):
            fx = 1j * p.G * (kx * ex + ky * exy)
            fy = 1j * p.G * (kx * exy + ky * ey)
            kf = (kx * fx + ky * fy) / k2
            vx = (fx - kx * kf) / (p.eta_s * k2)
            vy = (fy - ky * kf) / (p.eta_s * k2)
            kap = (1j * kx * vx, 1j * ky * vx, 1j * kx * vy, 1j * ky * vy)
            Cb = np.broadcast_to(C0[:, None], (4, kx.size)).astype(complex)
            col = upper_convected(Cb, kap)  # (4, M)
            M[:, :, jj] += col.T
        return M

    def propagate(self, kx0, ky0, strain, steps_per_strain=400, record_every=4):
        """Propagators Phi(t) (shape (n_rec, M, 4, 4)) from t = 0 for the given initial
        wavevectors, by the exponential midpoint rule with exact diffusion; returns
        (strain at each record, Phi)."""
        p = self.p
        ed = p.eps_dot
        kx0, ky0 = np.atleast_1d(kx0).astype(float), np.atleast_1d(ky0).astype(float)
        n = int(math.ceil(strain * steps_per_strain))
        dt = strain / ed / n
        Phi = np.broadcast_to(np.eye(4, dtype=complex), (kx0.size, 4, 4)).copy()
        rec_s, rec = [0.0], [Phi.copy()]
        t = 0.0
        for i in range(n):
            tm = t + dt / 2
            M = self.generator(kx0 * np.exp(-ed * tm), ky0 * np.exp(ed * tm))
            # exact diffusion over [t, t+dt]
            integral = (kx0**2 * (np.exp(-2 * ed * t) - np.exp(-2 * ed * (t + dt)))
                        + ky0**2 * (np.exp(2 * ed * (t + dt)) - np.exp(2 * ed * t))) / (2 * ed)
            Phi = np.exp(-p.D * integral)[:, None, None] * (expm(M * dt) @ Phi)
            t += dt
            if (i + 1) % record_every == 0 or i == n - 1:
                rec_s.append(ed * t)
                rec.append(Phi.copy())
        return np.array(rec_s), np.array(rec)

    # --- gains ----------------------------------------------------------------
    def lattice_modes(self, N=128, kr_lattice="golden"):
        """Initial physical wavevectors of the solver's dealiased lattice modes (k != 0)."""
        p = self.p
        q = Params(**{**p.__dict__, "N": N, "kr_lattice": kr_lattice})
        s = KRSolver(q, steps_per_period=10)
        keep = s.keep.copy()
        keep[0, 0] = False
        return s.kx0[keep], s.ky0[keep]

    def noise_gain(self, strain=3.0, N=128, ell=None, cutoff=8.0, **kw):
        """Expected rms(t)/rms(0) of the (xx, xy, yy) fluctuation for the solver's initial
        noise (iid in xx, xy, yy; Gaussian filter of width ell; default sqrt(D lam))."""
        p = self.p
        ell = math.sqrt(p.D * p.lam) if ell is None else ell
        kx, ky = self.lattice_modes(N)
        f2 = np.exp(-(kx**2 + ky**2) * ell**2)  # filter squared
        sel = f2 > math.exp(-cutoff**2)
        kx, ky, f2 = kx[sel], ky[sel], f2[sel]
        s, Phi = self.propagate(kx, ky, strain, **kw)
        B = Phi[:, :, [XX, XY, YY]][:, :, :, [XX, XY, YY]]
        num = np.sum(f2[None, :] * np.sum(np.abs(B) ** 2, axis=(2, 3)), axis=1)
        den = 3 * np.sum(f2)
        return s, np.sqrt(num / den)

    def mode_gain(self, kx0, ky0, strain=3.0, **kw):
        """Largest singular value of the (xx, xy, yy) block of Phi(t) for each mode."""
        s, Phi = self.propagate(kx0, ky0, strain, **kw)
        B = Phi[:, :, [XX, XY, YY]][:, :, :, [XX, XY, YY]]
        return s, np.linalg.svd(B, compute_uv=False)[..., 0]

    def optimal_gain(self, strain=3.0, kmag=None, n_angle=181, **kw):
        """G_opt(T): max over initial orientation (and over the given |k0| values) of the
        largest singular value. kmag defaults to one small |k0| (2 pi, the cell's lowest
        mode at H = 1), where diffusion barely acts over the transient."""
        kmag = np.atleast_1d([2 * np.pi] if kmag is None else kmag)
        th = np.linspace(0, np.pi, n_angle)[:-1]  # k and -k are the same mode
        K, TH = np.meshgrid(kmag, th, indexing="ij")
        kx0, ky0 = (K * np.cos(TH)).ravel(), (K * np.sin(TH)).ravel()
        s, g = self.mode_gain(kx0, ky0, strain, **kw)
        g = g.reshape(len(s), len(kmag), len(th))
        best = g.reshape(len(s), -1).argmax(axis=1)
        ib, jb = np.unravel_index(best, (len(kmag), len(th)))
        return dict(strain=s, G_opt=g.max(axis=(1, 2)), angle_deg=np.degrees(th[jb]),
                    kmag=kmag[ib], gains=g, angles_deg=np.degrees(th), kmags=kmag)


# --- single-mode and few-mode initial perturbations for sweep_kr.py (--init-mode) ------
def _mode_gains(s, kv, cand, strain=3.0, steps_per_strain=200):
    """Peak gain, its strain and the optimal complex shape (xx, xy, yy) for each lattice mode
    in cand (list of (n1, n2)) of solver s."""
    N = s.p.N
    kx0_all, ky0_all = to_host(s.kx0), to_host(s.ky0)  # host copies (GPU solver)
    kx0 = np.array([kx0_all[a % N, b % N] for a, b in cand])
    ky0 = np.array([ky0_all[a % N, b % N] for a, b in cand])
    st, Phi = kv.propagate(kx0, ky0, strain, steps_per_strain=steps_per_strain)
    B = Phi[:, :, [XX, XY, YY]][:, :, :, [XX, XY, YY]]
    sv = np.linalg.svd(B, compute_uv=False)[..., 0]  # (n_rec, n_modes)
    best_t = sv.argmax(axis=0)
    out = []
    for j, (a, b) in enumerate(cand):
        _, _, Vh = np.linalg.svd(B[best_t[j], j])
        out.append(dict(n=(a, b), angle_deg=float(np.degrees(np.arctan2(ky0[j], kx0[j])) % 180),
                        gain=float(sv[best_t[j], j]), strain_peak=float(st[best_t[j]]),
                        shape=np.conj(Vh[0])))
    return out


def _half_plane_modes(nmax):
    """One of each +-n pair with |n1|, |n2| <= nmax, n != 0."""
    return [(a, b) for a in range(0, nmax + 1) for b in range(-nmax, nmax + 1)
            if (a > 0 or b > 0) and not (a == 0 and b < 0)]


def lattice_mode_choice(s, kv, spec="optimal", nmax=4, strain=3.0, steps_per_strain=200):
    """The lattice modes of solver s named by spec, each with its most-amplified shape.

    spec, as given to sweep_kr.py --init-mode:
      'optimal'      the most amplified lattice mode with |n1|, |n2| <= nmax;
      'pair'         that mode plus the most amplified mode in the mirror lobe (initial
                     wavevector angle on the other side of 90 degrees), the two oblique
                     waves that can interact;
      'N1,N2'        one given mode;
      'N1,N2;M1,M2;...'  several given modes.
    Returns a list of dicts (lattice indices, initial wavevector angle in degrees from the
    extension axis, predicted peak gain and its strain, complex shape vector (xx, xy, yy) =
    the leading right singular vector of the mode's propagator at the peak)."""
    if spec in ("optimal", "pair"):
        g = _mode_gains(s, kv, _half_plane_modes(nmax), strain, steps_per_strain)
        first = max(g, key=lambda m: m["gain"])
        if spec == "optimal":
            return [first]
        side = first["angle_deg"] < 90
        mirror = max((m for m in g if (m["angle_deg"] < 90) != side and 0 < m["angle_deg"] % 90),
                     key=lambda m: m["gain"])
        return [first, mirror]
    cand = [tuple(int(x) for x in part.split(",")) for part in spec.split(";")]
    return _mode_gains(s, kv, cand, strain, steps_per_strain)


def add_mode_perturbation(s, amp, spec="optimal", nmax=4, strain=3.0):
    """Add to solver s (non-log, at a KR period boundary) the lattice modes named by spec
    (see lattice_mode_choice), each a +-n pair shaped as its optimal linear perturbation,
    with coefficient norms in the ratio of the weights (default equal; 'pair@W' gives the
    partner weight W, 'N1,N2@W1;M1,M2@W2' each mode its own) and zero relative phase, the sum scaled so that the peak
    of |delta C_ij| over x and ij is amp (the same amplitude measure as KRSolver.perturb).
    Returns a dict with the chosen modes (without the shape vectors)."""
    p = s.p
    if p.log_conformation or p.L_max:
        raise ValueError("--init-mode needs non-log conformation and L_max = 0")
    kv = Kelvin(p)
    # optional weights: 'pair@W' (partner weight W) or 'N1,N2@W1;M1,M2@W2'
    parts = spec.split(";")
    weights = [float(x.partition("@")[2] or 1) for x in parts]
    base = ";".join(x.partition("@")[0] for x in parts)
    modes = lattice_mode_choice(s, kv, base, nmax, strain)
    if base == "pair":
        weights = [1.0, weights[0]]
    N = p.N
    F = np.zeros((3, N, N), complex)
    for m, w in zip(modes, weights):
        m["weight"] = w
        a, b = m["n"]
        for comp, v in zip(range(3), m["shape"]):
            F[comp, a % N, b % N] += w * v
            F[comp, -a % N, -b % N] += w * np.conj(v)
    field = np.fft.ifft2(F).real
    F *= amp / np.abs(field).max()
    s.Ch[:3] += s.xp.asarray(F)
    info = [{k: v for k, v in m.items() if k != "shape"} | {"shape_abs": [float(x) for x in np.abs(m["shape"])]}
            for m in modes]
    return {"spec": spec, "modes": info}
