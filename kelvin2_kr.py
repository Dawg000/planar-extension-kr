"""Second-order Kelvin modes: the interaction products of two (or more) amplified Kelvin
modes about the homogeneous state in planar extension, for the models in kr_solver.py.

kelvin_kr.py follows each Fourier mode c_j exp(i k_j(t).x) of the conformation perturbation
at linear order. At second order, two modes a (k_a) and b (k_b) force the modes at k_a + k_b
and k_a - k_b. Both are Kelvin modes too (the base flow carries k_a + k_b to
k_a(t) + k_b(t)), so a product obeys the linear Kelvin ODE of its own wavevector plus a
forcing quadratic in the two parents:

    dc3/dt = M(k3(t)) c3 - D |k3(t)|^2 c3 + Q(c_a(t), k_a(t); c_b(t), k_b(t)),

    Q = UC(c_a, kappa_b) + UC(c_b, kappa_a)                       (stretching)
        + D2R(C0)[c_a, c_b]                                       (relaxation curvature)
        - (v_a . i k_b) c_b - (v_b . i k_a) c_a                    (advection)

with v_j the Stokes velocity of mode j and kappa_j = i k_j v_j^T its velocity gradient
(the same formulas as kr_solver.stokes_velocity_hat and KRSolver.rhs). The difference mode
uses (conj(c_b), -k_b) in place of (c_b, k_b); a mode's own harmonic 2 k_a uses a = b with
the forcing halved (Q(c, c)/2). D2R is the second derivative of kr_solver.relaxation at the
base state, by a central difference of complex steps (error O(h^2), checked by --check).

Amplitudes are physical Fourier coefficients (delta C(x) = sum_k c_k exp(i k.x) + c.c.);
the size reported is 2 sqrt(mean over xx, xy, yy of |c|^2), the same measure as the mode
tracking of saved sweep_kr.py fields. Seeds are built exactly as sweep_kr.py --init-mode
builds them (kelvin_kr.add_mode_perturbation), so a run here is the second-order expansion
of that simulation. Valid while every mode stays well below O(1) (in practice, until the
product approaches its parents, about strain 1 at threshold).

Non-log conformation and L_max = 0 only (the standard runs), as in kelvin_kr.py.

  python kelvin2_kr.py run   --tau-R 0.0066667 --eps-dot 3.16 --modes pair --amp 2.5e-5
                             [--strain 3] [--csv out.csv]
      Parents at linear order and all their second-order products (sums, differences,
      harmonics); prints each one's peak amplitude and strain, writes the series.

  python kelvin2_kr.py rank  --tau-R 0.0066667 --eps-dot 3.16 --main 1,3
                             --partners "4,-1 1,0 0,1 2,-1 1,2 1,-1 3,2 2,6" [--csv out.csv]
      For each partner (equal weights, unit seed amplitude): the largest second-order
      product per A^2 (sum or difference; harmonics listed apart) and its peak strain.
      If the transition is decided once a product reaches a fixed size, the threshold
      scales as A_c ~ (that peak)^(-1/2), so the ranking predicts the partner ordering.

  python kelvin2_kr.py check --tau-R 0.0066667 --eps-dot 3.16
      Convergence of the relaxation Hessian in its step and of the time stepping.
"""

import argparse
import math

import numpy as np
from scipy.linalg import expm

from kelvin_kr import Kelvin, add_mode_perturbation
from kr_solver import KRSolver, Params, XX, XY, YY, ZZ, relaxation, upper_convected


def amp_measure(c):
    """2 sqrt(mean |c_ij|^2 over xx, xy, yy): the peak-to-mean size of one +-k pair."""
    c = np.asarray(c)
    return float(2 * np.sqrt(np.mean(np.abs(c[:3]) ** 2)))


class SecondOrder:
    def __init__(self, p: Params, steps_per_period=1000, hess_h=1e-4):
        if p.log_conformation or p.L_max:
            raise ValueError("kelvin2_kr assumes non-log conformation and L_max = 0")
        self.p = p
        self.kv = Kelvin(p)
        self.C0 = self.kv.C0
        self.s = KRSolver(p, steps_per_period)  # for the lattice and the seed shapes
        self.hess_h = hess_h

    # --- pieces of the quadratic forcing --------------------------------------
    def k0(self, n):
        N = self.p.N
        a, b = n
        return np.array([self.s.kx0[a % N, b % N], self.s.ky0[a % N, b % N]])

    def velocity(self, c, k):
        p = self.p
        kx, ky = k
        k2 = kx**2 + ky**2
        fx = 1j * p.G * (kx * c[XX] + ky * c[XY])
        fy = 1j * p.G * (kx * c[XY] + ky * c[YY])
        kf = (kx * fx + ky * fy) / k2
        return np.array([(fx - kx * kf) / (p.eta_s * k2), (fy - ky * kf) / (p.eta_s * k2)])

    @staticmethod
    def kappa(v, k):
        return (1j * k[0] * v[0], 1j * k[1] * v[0], 1j * k[0] * v[1], 1j * k[1] * v[1])

    def relax_hessian(self, a, b):
        """D2R(C0)[a, b] (complex bilinear), by central differences of complex steps."""
        na, nb = np.abs(a).max(), np.abs(b).max()
        if na == 0 or nb == 0:
            return np.zeros(4, complex)
        ah, bh = a / na, b / nb
        h = self.hess_h * np.abs(self.C0).max()
        C0 = self.C0.astype(complex)
        R = lambda d: relaxation(C0 + h * d, self.p)
        H = (R(ah + bh) - R(ah - bh) - R(bh - ah) + R(-ah - bh)) / (4 * h * h)
        return H * na * nb

    def quad(self, ca, ka, cb, kb):
        """Coefficient of exp(i (ka + kb).x) in the quadratic part of dC/dt."""
        va, vb = self.velocity(ca, ka), self.velocity(cb, kb)
        uc = upper_convected(ca, self.kappa(vb, kb)) + upper_convected(cb, self.kappa(va, ka))
        adv = 1j * (va @ kb) * cb + 1j * (vb @ ka) * ca
        return uc + self.relax_hessian(ca, cb) - adv

    # --- seeds -----------------------------------------------------------------
    def seed(self, spec, amp, nmax=4):
        """Fourier coefficients of the seed that sweep_kr.py --init-mode spec --amp amp
        adds: list of (n, c) with c the physical coefficient at +n."""
        s = self.s
        N = self.p.N
        Ch0 = s.Ch.copy()
        info = add_mode_perturbation(s, amp, spec, nmax)
        dCh = s.Ch - Ch0
        s.Ch = Ch0
        out = []
        for m in info["modes"]:
            a, b = m["n"]
            c = np.zeros(4, complex)
            c[:3] = dCh[:3, a % N, b % N] / N**2
            out.append((tuple(int(x) for x in m["n"]), c))
        return out, info

    # --- integration -------------------------------------------------------------
    def products(self, parents):
        """Second-order products of the parents: list of (label, kind, i, sign_j, j, factor)
        meaning forcing factor * Q(c_i, k_i; s c_j, s k_j) (s = +1, or -1 with conj)."""
        prods = []
        for i in range(len(parents)):
            for j in range(i, len(parents)):
                ni, nj = parents[i][0], parents[j][0]
                if i == j:
                    prods.append(((2 * ni[0], 2 * ni[1]), f"2x{ni}", i, +1, j, 0.5))
                    continue
                prods.append(((ni[0] + nj[0], ni[1] + nj[1]), f"{ni}+{nj}", i, +1, j, 1.0))
                prods.append(((ni[0] - nj[0], ni[1] - nj[1]), f"{ni}-{nj}", i, -1, j, 1.0))
        return prods

    def run(self, parents, strain=3.0, steps_per_strain=400, record_every=4):
        """Integrate the parents (linear Kelvin) and their second-order products.
        parents: list of (n, c0). Returns (strain array, dict label -> amplitude series,
        dict label -> product lattice index)."""
        p, kv = self.p, self.kv
        ed = p.eps_dot
        prods = self.products(parents)
        K0 = [self.k0(n) for n, _ in parents]
        P0 = [self.k0(n) for n, *_ in prods]
        c = [np.asarray(c0, complex).copy() for _, c0 in parents]
        q = [np.zeros(4, complex) for _ in prods]
        nstep = int(math.ceil(strain * steps_per_strain))
        dt = strain / ed / nstep
        labels = [f"parent {n}" for n, _ in parents] + [lab for _, lab, *_ in prods]
        series = {lab: [] for lab in labels}
        rec = []

        def record(t):
            rec.append(ed * t)
            for (n, _), ci in zip(parents, c):
                series[f"parent {n}"].append(amp_measure(ci))
            for (_, lab, *_), qi in zip(prods, q):
                series[lab].append(amp_measure(qi))

        def step_ops(k0s, t, h):
            """exp(M h) times the exact diffusion factor over [t, t + h], midpoint M."""
            k0s = np.array(k0s)
            kx0, ky0 = k0s[:, 0], k0s[:, 1]
            tm = t + h / 2
            M = kv.generator(kx0 * np.exp(-ed * tm), ky0 * np.exp(ed * tm))
            integral = (kx0**2 * (np.exp(-2 * ed * t) - np.exp(-2 * ed * (t + h)))
                        + ky0**2 * (np.exp(2 * ed * (t + h)) - np.exp(2 * ed * t))) / (2 * ed)
            return np.exp(-p.D * integral)[:, None, None] * expm(M * h)

        def kt(k0, t):
            return k0 * np.array([np.exp(-ed * t), np.exp(ed * t)])

        t = 0.0
        record(t)
        for it in range(nstep):
            Ep_half = step_ops(K0, t, dt / 2)
            Ep_full = step_ops(K0, t, dt)
            Eq_full = step_ops(P0, t, dt)
            Eq_half = step_ops(P0, t + dt / 2, dt / 2)
            tm = t + dt / 2
            cm = [Ep_half[i] @ c[i] for i in range(len(c))]
            for m, (_, _, i, sg, j, fac) in enumerate(prods):
                cb = cm[j] if sg > 0 else np.conj(cm[j])
                F = fac * self.quad(cm[i], kt(K0[i], tm), cb, sg * kt(K0[j], tm))
                # variation of constants, midpoint rule for the forcing
                q[m] = Eq_full[m] @ q[m] + dt * (Eq_half[m] @ F)
            c = [Ep_full[i] @ c[i] for i in range(len(c))]
            t += dt
            if (it + 1) % record_every == 0 or it == nstep - 1:
                record(t)
        index = {f"parent {n}": n for n, _ in parents}
        index.update({lab: n for n, lab, *_ in prods})
        return np.array(rec), {k: np.array(v) for k, v in series.items()}, index

    # --- third order -------------------------------------------------------------
    def relax_d3(self, a, b, c):
        """D3R(C0)[a, b, c] (complex trilinear), by central differences over the 8 sign
        combinations of a, b, c (error O(h^2))."""
        na, nb, nc = (np.abs(x).max() for x in (a, b, c))
        if na == 0 or nb == 0 or nc == 0:
            return np.zeros(4, complex)
        ah, bh, ch = a / na, b / nb, c / nc
        h = 10 * self.hess_h * np.abs(self.C0).max()
        C0 = self.C0.astype(complex)
        tot = np.zeros(4, complex)
        for s1 in (1, -1):
            for s2 in (1, -1):
                for s3 in (1, -1):
                    tot += s1 * s2 * s3 * relaxation(C0 + h * (s1 * ah + s2 * bh + s3 * ch), self.p)
        return tot / (8 * h**3) * na * nb * nc

    def kvec_label(self, n):
        """Initial wavevector of lattice label n (any integers; (0, 0) allowed)."""
        if n == (0, 0):
            return np.zeros(2)
        return self.k0(n)

    def run_orders(self, parents, order=3, strain=3.0, steps_per_strain=400, record_every=4):
        """Weakly nonlinear expansion to the given order (2 or 3) about the homogeneous state.

        The field is sum over orders m of sum over lattice labels n of c_m[n] exp(i k_n(t).x),
        with c_m[-n] = conj(c_m[n]). Order 1: the parents (linear Kelvin). Order 2: forced by
        (1/2) sum over ordered pairs p + q = n of Q(c1_p, c1_q), including the mean mode
        n = (0, 0) (no velocity, no diffusion). Order 3: forced by sum over ordered pairs
        (p in order 1, q in order 2) of Q(c1_p, c2_q) plus (1/6) sum over ordered triples of
        order-1 labels of D3R[c1_p, c1_q, c1_r] (the only cubic term). Order 3 therefore also
        corrects the parents themselves (self-interaction through the mean mode and the
        harmonics). Exponential integrator, exact diffusion, second order in the step.

        Returns (strain array, dict (order, n) -> amplitude series, dict n -> total series),
        amplitudes in the measure of amp_measure (one +-n pair); totals sum the orders'
        complex coefficients before taking the size."""
        p, kv = self.p, self.kv
        ed = p.eps_dot
        canon = lambda n: n if (n[0] > 0 or (n[0] == 0 and n[1] >= 0)) else (-n[0], -n[1])
        neg = lambda n: (-n[0], -n[1])
        add = lambda a, b: (a[0] + b[0], a[1] + b[1])
        L1 = set()
        for n, _ in parents:
            L1 |= {n, neg(n)}
        L2 = {add(a, b) for a in L1 for b in L1}
        L3 = {add(a, b) for a in L1 for b in L2} if order >= 3 else set()
        H = {1: sorted({canon(n) for n in L1}), 2: sorted({canon(n) for n in L2}),
             3: sorted({canon(n) for n in L3})}
        H = {m: v for m, v in H.items() if m <= order}
        c = {m: {n: np.zeros(4, complex) for n in H[m]} for m in H}
        for n, c0 in parents:
            c[1][canon(n)] = np.asarray(c0, complex).copy() if canon(n) == n else np.conj(c0)
        # all canonical labels that need a propagator
        labels = sorted(set().union(*H.values()))
        K0 = {n: self.kvec_label(n) for n in labels}
        Mzero = self.kv.A0 + self.kv.J

        def get(m, n):
            cn = canon(n)
            v = c[m].get(cn) if m in c else None
            if v is None:
                return None
            return v if cn == n else np.conj(v)

        def ops(t, h):
            nz = [n for n in labels if n != (0, 0)]
            out = {}
            if nz:
                k0 = np.array([K0[n] for n in nz])
                kx0, ky0 = k0[:, 0], k0[:, 1]
                tm = t + h / 2
                M = kv.generator(kx0 * np.exp(-ed * tm), ky0 * np.exp(ed * tm))
                integral = (kx0**2 * (np.exp(-2 * ed * t) - np.exp(-2 * ed * (t + h)))
                            + ky0**2 * (np.exp(2 * ed * (t + h)) - np.exp(2 * ed * t))) / (2 * ed)
                dfac = np.exp(-p.D * integral)
                for i, n in enumerate(nz):
                    out[n] = dfac[i] * expm(M[i] * h)
            if (0, 0) in labels:
                out[(0, 0)] = expm(Mzero * h)
            return out

        def kt(n, t):
            return K0[canon(n)] * (1 if canon(n) == n else -1) * np.array([np.exp(-ed * t), np.exp(ed * t)])

        def quad(ca, na, cb, nb, t):
            ka, kb = kt(na, t), kt(nb, t)
            if na == (0, 0) or nb == (0, 0):
                # the mean mode carries no velocity: only stretching by the other's gradient
                # and the relaxation curvature (no advection by, or of, a uniform field)
                if na == (0, 0) and nb == (0, 0):
                    return self.relax_hessian(ca, cb)
                cm, cw, kw = (ca, cb, kb) if na == (0, 0) else (cb, ca, ka)
                vw = self.velocity(cw, kw)
                return upper_convected(cm, self.kappa(vw, kw)) + self.relax_hessian(ca, cb)
            return self.quad(ca, ka, cb, kb)

        def forcing2(c1m, t):
            F = {n: np.zeros(4, complex) for n in H[2]}
            full1 = {n: (c1m[canon(n)] if canon(n) == n else np.conj(c1m[canon(n)])) for n in L1}
            for a in L1:
                for b in L1:
                    s = canon(add(a, b))
                    if s != add(a, b):
                        continue  # the conjugate label is filled by symmetry
                    F[s] += 0.5 * quad(full1[a], a, full1[b], b, t)
            return F

        def forcing3(c1m, c2m, t):
            F = {n: np.zeros(4, complex) for n in H[3]}
            full1 = {n: (c1m[canon(n)] if canon(n) == n else np.conj(c1m[canon(n)])) for n in L1}
            full2 = {n: (c2m[canon(n)] if canon(n) == n else np.conj(c2m[canon(n)])) for n in L2}
            for a in L1:
                for b in L2:
                    s = add(a, b)
                    if canon(s) != s:
                        continue
                    F[s] += quad(full1[a], a, full2[b], b, t)
            for a in L1:
                for b in L1:
                    for d in L1:
                        s = add(add(a, b), d)
                        if canon(s) != s:
                            continue
                        F[s] += self.relax_d3(full1[a], full1[b], full1[d]) / 6.0
            return F

        nstep = int(math.ceil(strain * steps_per_strain))
        dt = strain / ed / nstep
        rec = []
        ser = {(m, n): [] for m in H for n in H[m]}
        tot = {n: [] for n in labels}

        def record(t):
            rec.append(ed * t)
            for m in H:
                for n in H[m]:
                    ser[(m, n)].append(amp_measure(c[m][n]))
            for n in labels:
                s = sum((c[m][n] for m in H if n in c[m]), np.zeros(4, complex))
                tot[n].append(amp_measure(s))

        t = 0.0
        record(t)
        for it in range(nstep):
            Eh = ops(t, dt / 2)
            Ef = ops(t, dt)
            Eh2 = ops(t + dt / 2, dt / 2)
            tm = t + dt / 2
            c1m = {n: Eh[n] @ c[1][n] for n in H[1]}
            F2 = forcing2(c1m, tm)
            if order >= 3:
                c2m = {n: Eh[n] @ c[2][n] + 0.5 * dt * F2[n] for n in H[2]}
                F3 = forcing3(c1m, c2m, tm)
                for n in H[3]:
                    c[3][n] = Ef[n] @ c[3][n] + dt * (Eh2[n] @ F3[n])
            for n in H[2]:
                c[2][n] = Ef[n] @ c[2][n] + dt * (Eh2[n] @ F2[n])
            for n in H[1]:
                c[1][n] = Ef[n] @ c[1][n]
            t += dt
            if (it + 1) % record_every == 0 or it == nstep - 1:
                record(t)
        return np.array(rec), {k: np.array(v) for k, v in ser.items()}, {k: np.array(v) for k, v in tot.items()}


def params_from(args):
    return Params("rolie_poly", eps_dot=args.eps_dot, tau_R=args.tau_R, beta=args.beta,
                  eta_s=args.eta_s, D=args.D, N=args.N, log_conformation=False, L_max=0.0)


def angle0(so, n):
    k = so.k0(n)
    return float(np.degrees(np.arctan2(k[1], k[0])) % 180)


def cmd_run(args):
    so = SecondOrder(params_from(args))
    parents, info = so.seed(args.modes, args.amp)
    st, ser, idx = so.run(parents, args.strain, args.steps_per_strain)
    print(f"Wi {args.eps_dot}, tau_R {args.tau_R}, seed '{args.modes}' at amp {args.amp}")
    print(f"{'mode':>22} {'n':>10} {'angle0':>7} {'peak amp':>10} {'at strain':>9}")
    for lab, a in ser.items():
        j = int(np.argmax(a))
        print(f"{lab:>22} {str(idx[lab]):>10} {angle0(so, idx[lab]):7.1f} {a[j]:10.3e} {st[j]:9.2f}")
    if args.csv:
        import pandas as pd
        df = pd.DataFrame({"strain": st, **{f"{lab} {idx[lab]}": a for lab, a in ser.items()}})
        df.to_csv(args.csv, index=False)
        print("series ->", args.csv)
    return st, ser, idx


def cmd_rank(args):
    so = SecondOrder(params_from(args))
    rows = []
    for part in args.partners.split():
        spec = f"{args.main};{part}"
        parents, _ = so.seed(spec, 1.0)
        st, ser, idx = so.run(parents, args.strain, args.steps_per_strain)
        pa = [ser[f"parent {n}"].max() for n, _ in parents]
        best = None
        lines = [n for n, _ in parents]
        for lab, a in ser.items():
            if lab.startswith("parent") or lab.startswith("2x"):
                continue
            n = idx[lab]
            # a product on a parent's line (e.g. (2,6) - (1,3) = (1,3)) is not a new direction
            if any(n[0] * m[1] - n[1] * m[0] == 0 for m in lines):
                continue
            j = int(np.argmax(a))
            if best is None or a[j] > best[1]:
                best = (lab, a[j], st[j], idx[lab])
        harm = max(ser[lab].max() for lab in ser if lab.startswith("2x"))
        if best is None:  # parallel pair: no product off the parents' line
            best = ("none (parallel)", 0.0, float("nan"), parents[0][0])
        rows.append(dict(partner=part, partner_angle=round(angle0(so, parents[1][0]), 1),
                         parent_peaks=f"{pa[0]:.3g}, {pa[1]:.3g}", product=best[0],
                         product_angle0=round(angle0(so, best[3]), 1) if best[1] else float("nan"),
                         peak_per_A2=best[1], at_strain=round(best[2], 2),
                         harmonic_peak_per_A2=harm,
                         predicted_rel_Ac=None))
    ref = rows[0]["peak_per_A2"]
    for r in rows:
        r["predicted_rel_Ac"] = round(math.sqrt(ref / r["peak_per_A2"]), 2) if r["peak_per_A2"] else float("inf")
    import pandas as pd
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(f"Wi {args.eps_dot}, tau_R {args.tau_R}, main mode {args.main}; amplitudes per unit seed A "
          f"(product per A^2); predicted A_c relative to the first partner")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    if args.csv:
        df.to_csv(args.csv, index=False)
    return df


def cmd_run3(args):
    so = SecondOrder(params_from(args))
    parents, _ = so.seed(args.modes, args.amp)
    st, ser, tot = so.run_orders(parents, 3, args.strain, args.steps_per_strain)
    print(f"Wi {args.eps_dot}, tau_R {args.tau_R}, seed '{args.modes}' at amp {args.amp}: peak of each order's part")
    print(f"{'order':>5} {'n':>10} {'angle0':>7} {'peak amp':>10} {'at strain':>9}")
    rows = sorted(ser.items(), key=lambda kv: (kv[0][0], -kv[1].max()))
    for (m, n), a in rows:
        j = int(np.argmax(a))
        ang = angle0(so, n) if n != (0, 0) else float("nan")
        print(f"{m:>5} {str(n):>10} {ang:7.1f} {a[j]:10.3e} {st[j]:9.2f}")
    if args.csv:
        import pandas as pd
        df = pd.DataFrame({"strain": st, **{f"order{m} {n}": a for (m, n), a in ser.items()},
                           **{f"total {n}": a for n, a in tot.items()}})
        df.to_csv(args.csv, index=False)
        print("series ->", args.csv)
    return st, ser, tot


def cmd_rank3(args):
    """Partner ranking from the third-order (second-generation) modes: for each partner,
    the largest third-order part at a label that is neither a parent nor on a parent's line
    (per unit seed amplitude cubed); if the transition is decided once the second
    generation reaches a fixed size, A_c ~ (that peak)^(-1/3)."""
    so = SecondOrder(params_from(args))
    rows = []
    for part in args.partners.split():
        parents, _ = so.seed(f"{args.main};{part}", 1.0)
        st, ser, tot = so.run_orders(parents, 3, args.strain, args.steps_per_strain)
        lines = [n for n, _ in parents]
        best2 = max(((a.max(), n, st[np.argmax(a)]) for (m, n), a in ser.items() if m == 2 and n != (0, 0)
                     and not any(n[0] * l[1] - n[1] * l[0] == 0 for l in lines)), default=(0.0, None, np.nan))
        best3 = max(((a.max(), n, st[np.argmax(a)]) for (m, n), a in ser.items() if m == 3 and n != (0, 0)
                     and not any(n[0] * l[1] - n[1] * l[0] == 0 for l in lines)), default=(0.0, None, np.nan))
        rows.append(dict(partner=part, gen1=str(best2[1]), gen1_per_A2=best2[0], gen1_strain=round(best2[2], 2),
                         gen2=str(best3[1]), gen2_per_A3=best3[0], gen2_strain=round(best3[2], 2)))
    import pandas as pd
    df = pd.DataFrame(rows)
    r2, r3 = df.gen1_per_A2.iloc[0], df.gen2_per_A3.iloc[0]
    df["pred_rel_Ac_2nd"] = [round(math.sqrt(r2 / v), 2) if v else float("inf") for v in df.gen1_per_A2]
    df["pred_rel_Ac_3rd"] = [round((r3 / v) ** (1 / 3), 2) if v else float("inf") for v in df.gen2_per_A3]
    pd.set_option("display.width", 220)
    print(f"Wi {args.eps_dot}, tau_R {args.tau_R}, main {args.main}: largest off-line product per A^2 (gen1) and "
          f"second-generation mode per A^3 (gen2); predicted A_c relative to the first partner")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    if args.csv:
        df.to_csv(args.csv, index=False)
    return df


def cmd_check(args):
    so = SecondOrder(params_from(args))
    parents, _ = so.seed("pair", 1.0)
    (na, ca), (nb, cb) = parents
    ka, kb = so.k0(na), so.k0(nb)
    print("relaxation Hessian D2R[a, b] vs step h (relative to max|C0|):")
    ref = None
    for h in (1e-2, 1e-3, 1e-4, 1e-5):
        so.hess_h = h
        H = so.relax_hessian(ca, cb)
        if ref is None:
            ref = H
        print(f"  h {h:.0e}: {np.array2string(H, precision=6)}")
    so.hess_h = 1e-4
    # symmetry of the forcing in its two arguments
    Qab, Qba = so.quad(ca, ka, cb, kb), so.quad(cb, kb, ca, ka)
    print("Q(a,b) - Q(b,a), relative:", float(np.abs(Qab - Qba).max() / np.abs(Qab).max()))
    print("time-step convergence of the largest product's peak:")
    for sps in (100, 200, 400, 800):
        st, ser, idx = so.run(parents, 2.0, sps)
        lab = max((l for l in ser if not l.startswith("parent")), key=lambda l: ser[l].max())
        print(f"  {sps} steps/strain: {lab} peak {ser[lab].max():.6e} at strain {st[np.argmax(ser[lab])]:.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "rank", "check", "run3", "rank3"):
        a = sub.add_parser(name)
        a.add_argument("--tau-R", type=float, required=True)
        a.add_argument("--eps-dot", type=float, required=True)
        a.add_argument("--beta", type=float, default=0.045)
        a.add_argument("--eta-s", type=float, default=1e-3)
        a.add_argument("--D", type=float, default=1e-3)
        a.add_argument("--N", type=int, default=128)
        a.add_argument("--strain", type=float, default=3.0)
        a.add_argument("--steps-per-strain", type=int, default=400)
        a.add_argument("--csv")
        if name in ("run", "run3"):
            a.add_argument("--modes", default="pair", help="as sweep_kr.py --init-mode")
            a.add_argument("--amp", type=float, default=1.0)
        if name in ("rank", "rank3"):
            a.add_argument("--main", default="1,3")
            a.add_argument("--partners", default="4,-1 1,0 0,1 2,-1 1,2 1,-1 3,2 2,6")
    args = ap.parse_args(argv)
    {"run": cmd_run, "rank": cmd_rank, "check": cmd_check, "run3": cmd_run3, "rank3": cmd_rank3}[args.cmd](args)


if __name__ == "__main__":
    main()
