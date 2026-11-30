"""Physical fields of saved sweep_kr.py frames (needs --save-fields), in one place for the
analysis scripts (fourier_kr, structure_kr, flowtype_kr, prl_*).

Each saved frame holds the fluctuation dC of the stress conformation S = tau/G + I about its
cell mean (xx, xy, yy, zz), the cell mean itself and the lattice A(t). Everything below is
derived from those: at Re = 0 the perturbation velocity follows exactly from dC (the same
Stokes solve the simulation uses), so velocity-based fields are exact too.

Fields for analysis (FIELDS; field_frames gives each as a zero-mean fluctuation, one
lattice-grid array per frame):
    txx, tyy, txy  stress fluctuation delta tau / G components (lab frame)
    N1             delta(tau_xx - tau_yy) / G (lab frame)
    stretch        chain stretch lambda = sqrt(tr C / 3)
  frame-invariant (from the full in-plane S and rate of strain D; see INVARIANTS):
    aniso          s1 - s2 = sqrt((Sxx - Syy)^2 + 4 Sxy^2), principal stress difference / G
    order          (s1 - s2) / (s1 + s2), orientation with the stretch divided out
    misalign_sin   sin 2(chi_S - chi_D): the angle from D's extension axis to S's major axis,
                   in a form without the jump at +-90 deg (the same line orientation), so its
                   spectrum is not polluted by artificial steps. 0 aligned, +-1 at +-45 deg
    power_base     tau':D0 = eps_dot N1' (the same spectrum as N1, by construction)
    power_flow     tau0:D'
    power_self     tau':D'
    wi             d1 / eps_dot - 1, d1 the extension rate of D (local Wi_R = tau_R d1)
The nonlinear fields are formed on a grid twice as fine as the lattice grid (components are
interpolated there exactly) and then truncated back to the lattice modes, which removes the
aliasing that forming them on the coarse grid would add to their spectra.
"""

import os

import numpy as np

from kr_solver import XX, XY, YY, ZZ, stokes_velocity_hat, stress_conformation
from sweep_kr import steady_state


# --- frames ---------------------------------------------------------------------------
def load_frames(folder, c):
    path = os.path.join(folder, "fields", f"case_{c:04d}.npz")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: rerun the sweep with --save-fields")
    with np.load(path) as d:
        frames = {k: d[k] for k in d.files}
    if frames["dC"].shape[1] < 4:
        raise SystemExit(
            f"case {c}: the stretch needs the zz component, which sweeps run "
            "before it was saved do not have; rerun with the current sweep_kr.py"
        )
    frames["strain"] = float(frames["eps_dot"]) * frames["t"]
    return frames


def cell_mean(frames, p, f):
    """Cell-mean stress conformation <S> (xx, xy, yy, zz) of frame f."""
    if "mean" in frames:
        return frames["mean"][f]
    return stress_conformation(steady_state(p), p)  # older sweeps: homogeneous state


def stretch_fluctuation(frames, p):
    """lambda - <lambda> on the lattice grid, one array per frame (float64)."""
    lam = stretch_field(frames, p)
    return lam - lam.mean(axis=(1, 2), keepdims=True)


def stretch_field(frames, p):
    """Chain stretch lambda = sqrt(tr C / 3) on the lattice grid, one array per frame."""
    dC = frames[
        "dC"
    ]  # float32; only the trace is promoted, to keep memory down at large N
    if "mean" in frames:
        mean_tr = frames["mean"][:, XX] + frames["mean"][:, YY] + frames["mean"][:, ZZ]
    else:  # older sweeps: the homogeneous steady state stands in for the cell average
        S0 = stress_conformation(steady_state(p), p)
        mean_tr = np.full(len(dC), S0[XX] + S0[YY] + S0[ZZ])
    tr_S = mean_tr[:, None, None] + (dC[:, XX] + dC[:, YY] + dC[:, ZZ]).astype(float)
    if p.L_max:  # tr(fC) = f tr C, f = a / (1 - trC / 3L^2), a = 1 - 1/L^2
        L2 = p.L_max**2
        tr_C = tr_S / ((1 - 1 / L2) + tr_S / (3 * L2))
    else:
        tr_C = tr_S
    return np.sqrt(tr_C / 3)


def resample(field, n):
    """Exact Fourier interpolation (n > N) or truncation to the lowest modes (n < N) of a
    periodic field on an N x N grid to an n x n grid (N, n even)."""
    N = field.shape[0]
    if n == N:
        return field
    F = np.fft.fftshift(np.fft.fft2(field))
    if n > N:
        pad = (n - N) // 2
        F = np.pad(F, ((pad, n - N - pad), (pad, n - N - pad)))
    else:
        cut = (N - n) // 2
        F = F[cut : cut + n, cut : cut + n]
    return np.fft.ifft2(np.fft.ifftshift(F)).real * (n / N) ** 2


# --- flow from the stress (Re = 0) ----------------------------------------------------
def perturbation_velocity_hat(dS, A, G, eta_s):
    """(kx, ky, vx_hat, vy_hat): wavevectors and the spectral perturbation velocity on the
    lattice grid, from one frame's stress fluctuation dS = tau/G - <tau/G> (xx, xy, yy, ...)."""
    N = dS.shape[-1]
    n = np.fft.fftfreq(N, 1.0 / N)
    n1, n2 = np.meshgrid(n, n, indexing="ij")
    B = 2 * np.pi * np.linalg.inv(A).T  # k = 2 pi A^-T n
    kx, ky = B[0, 0] * n1 + B[0, 1] * n2, B[1, 0] * n1 + B[1, 1] * n2
    vx, vy = stokes_velocity_hat(np.fft.fft2(dS[:3]), kx, ky, G, eta_s)
    return kx, ky, vx, vy


def velocity_gradient(dS, A, G, eta_s, eps_dot):
    """Full velocity gradient (kxx, kxy, kyx, kyy), kappa_ij = du_i/dx_j, on the lattice grid,
    from one frame's stress fluctuation dS = tau/G - <tau/G> (xx, xy, yy, ...)."""
    kx, ky, vx, vy = perturbation_velocity_hat(dS, A, G, eta_s)
    d = lambda k, v: np.fft.ifft2(1j * k * v).real
    return (eps_dot + d(kx, vx), d(ky, vx), d(kx, vy), -eps_dot + d(ky, vy))


def streamfunction(kx, ky, vx, vy):
    """Perturbation streamfunction psi' on the lattice grid, v = (d psi'/dy, -d psi'/dx):
    psi'_hat = i (kx vy_hat - ky vx_hat) / |k|^2, with zero mean."""
    k2 = kx**2 + ky**2
    k2[0, 0] = 1.0
    ph = 1j * (kx * vy - ky * vx) / k2
    ph[0, 0] = 0
    return np.fft.ifft2(ph).real


def flow_type(kxx, kxy, kyx, kyy):
    """xi = (|D| - |Omega|) / (|D| + |Omega|) for 2D velocity-gradient components."""
    dxy = 0.5 * (kxy + kyx)
    D = np.sqrt(kxx**2 + kyy**2 + 2 * dxy**2)
    W = np.sqrt(2) * np.abs(0.5 * (kxy - kyx))
    with np.errstate(invalid="ignore", divide="ignore"):
        xi = (D - W) / (D + W)
    return np.where(D + W > 0, xi, 0.0)


def principal_angle(axx, axy, ayy):
    """Angle from x of the major principal axis of a symmetric 2x2 field, in [-pi/2, pi/2]."""
    return 0.5 * np.arctan2(2 * axy, axx - ayy)


# --- frame-invariant fields -----------------------------------------------------------
INVARIANTS = (
    "aniso",
    "order",
    "misalign",
    "power_base",
    "power_flow",
    "power_self",
    "wi",
)


def flow_fields(frames, p, f, names, n):
    """Fields of frame f on an n x n grid of the lattice cell (n >= N): a dict with any of
    'xi' and the INVARIANTS (plus 'misalign_sin') named in names, and the scales the
    flowtype_kr panels print ('<name>_mean', 'P0' = tau0:D0, 'self_mean', 'visc_check',
    'wi_range', 'wi_base'). Components are interpolated exactly to the n grid before they
    are combined. aniso, order and wi are returned as fluctuations about their n-grid mean,
    misalign in degrees."""
    dS, A = frames["dC"][f].astype(float), frames["lattice"][f]
    kx, ky, vx, vy = perturbation_velocity_hat(dS, A, p.G, p.eta_s)
    out = {}
    names = set(names)
    flow = {"xi", "misalign", "misalign_sin", "wi"} | {
        k for k in names if k.startswith("power")
    }
    if names & flow:
        d = lambda k, v: resample(np.fft.ifft2(1j * k * v).real, n)
        dxx, dxy_, dyx, dyy = d(kx, vx), d(ky, vx), d(kx, vy), d(ky, vy)  # grad v'
        kap = (p.eps_dot + dxx, dxy_, dyx, -p.eps_dot + dyy)
        Dp = (dxx, 0.5 * (dxy_ + dyx), dyy)  # D' (xx, xy, yy)
    if "xi" in names:
        out["xi"] = flow_type(*kap)
    if names - {"xi"}:
        m = cell_mean(frames, p, f)
        dSu = [resample(dS[i], n) for i in (XX, XY, YY)]
        Sxx, Sxy, Syy = (m[i] + s for i, s in zip((XX, XY, YY), dSu))
    if "aniso" in names or "order" in names:
        dlt = np.hypot(Sxx - Syy, 2 * Sxy)
        for name, val in (("aniso", dlt), ("order", dlt / (Sxx + Syy))):
            if name in names:
                out[name + "_mean"] = float(val.mean())
                out[name] = val - out[name + "_mean"]
    if names & {"misalign", "misalign_sin"}:
        a = principal_angle(Sxx, Sxy, Syy) - principal_angle(kap[0], Dp[1], kap[3])
        if "misalign" in names:
            out["misalign"] = np.degrees((a + np.pi / 2) % np.pi - np.pi / 2)
        if "misalign_sin" in names:
            out["misalign_sin"] = np.sin(2 * a)
    if any(k.startswith("power") for k in names):
        G = p.G
        out["P0"] = G * p.eps_dot * (m[XX] - m[YY])  # tau0:D0
        if "power_base" in names:
            out["power_base"] = G * p.eps_dot * (dSu[0] - dSu[2])
        if "power_flow" in names:
            out["power_flow"] = G * (
                (m[XX] - 1) * Dp[0] + 2 * m[XY] * Dp[1] + (m[YY] - 1) * Dp[2]
            )
        if "power_self" in names:
            ps = G * (dSu[0] * Dp[0] + 2 * dSu[1] * Dp[1] + dSu[2] * Dp[2])
            out["power_self"] = ps
            out["self_mean"] = float(ps.mean())
            out["visc_check"] = float(
                -2 * p.eta_s * (Dp[0] ** 2 + 2 * Dp[1] ** 2 + Dp[2] ** 2).mean()
            )
    if "wi" in names:
        d1 = np.hypot(0.5 * (kap[0] - kap[3]), Dp[1])
        out["wi"] = d1 / p.eps_dot - 1
        out["wi_range"] = (p.tau_R * float(d1.min()), p.tau_R * float(d1.max()))
        out["wi_base"] = p.tau_R * p.eps_dot
    return out


# --- registry for analysis ------------------------------------------------------------
FIELDS = {
    "txx": "δτxx/G",
    "tyy": "δτyy/G",
    "txy": "δτxy/G",
    "N1": "δN1/G",
    "stretch": "δλ",
    "aniso": "δ(s₁ − s₂)",
    "order": "δ[(s₁ − s₂)/(s₁ + s₂)]",
    "misalign_sin": "sin 2(χ_S − χ_D)",
    "power_base": "τ′:D₀",
    "power_flow": "τ₀:D′",
    "power_self": "τ′:D′",
    "wi": "d₁/ε̇ − 1",
}
DERIVED = (
    "aniso",
    "order",
    "misalign_sin",
    "power_base",
    "power_flow",
    "power_self",
    "wi",
)


def field_frames(frames, p, name):
    """The chosen fluctuation field (a FIELDS name), one lattice-grid array per frame
    (zero mean, float64)."""
    if name not in FIELDS:
        raise SystemExit(f"unknown field {name!r}; choose from {', '.join(FIELDS)}")
    dC = frames["dC"]
    if name == "stretch":
        lam = stretch_field(frames, p)
        f = lam - lam.mean(axis=(1, 2), keepdims=True)
    elif name == "N1":
        f = (dC[:, 0] - dC[:, 2]).astype(float)
    elif name in DERIVED:  # formed on a 2x grid, truncated back to the lattice modes
        N = dC.shape[-1]
        f = np.array(
            [
                resample(flow_fields(frames, p, i, {name}, 2 * N)[name], N)
                for i in range(len(dC))
            ]
        )
    else:
        f = dC[:, {"txx": 0, "txy": 1, "tyy": 2}[name]].astype(float)
    return f - f.mean(axis=(1, 2), keepdims=True)
