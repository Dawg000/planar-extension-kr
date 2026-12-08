"""Check and benchmark the GPU path of kr_solver (run on the machine with the GPU).

1. Environment: CuPy version, GPU name, memory (Blackwell cards need cupy-cuda12x >= 13.4).
2. Agreement: the same case on CPU and GPU, from the same initial state, for --periods KR
   periods. The relative L2 difference of C - <C> and of <C> should sit near roundoff
   (expect ~1e-14 to 1e-11; it grows with the instability's gain over the run).
   Cases: the PRL point (Z = 50, Wi = 10) in log and non-log form, finite extensibility,
   and stochastic forcing.
3. Benchmark: ms per time step on the GPU (and on one CPU thread up to --cpu-max-N),
   the speed-up, and the GPU memory a run of each size needs.

Usage, from the folder with kr_solver.py and sweep_kr.py:
    python gpu_check_kr.py                       # agreement + benchmark N = 128 ... 2048
    python gpu_check_kr.py --N 128,512,4096 --cpu-max-N 256
    python gpu_check_kr.py --skip-agree          # benchmark only
    python gpu_check_kr.py --skip-agree --bench-nonlog   # standard (non-log) runs
"""

import argparse
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")  # CPU timings: one thread, as in sweeps

import numpy as np

from kr_solver import XX, KRSolver, Params
from sweep_kr import steady_state

PRL = dict(
    model="rolie_poly", eps_dot=10.0, tau_R=0.0067, eta_s=1e-3, beta=0.045, D=1e-3
)
CASES = {
    "PRL point, log": (dict(PRL, log_conformation=True), dict(amp=0.05)),
    "PRL point, non-log": (dict(PRL), dict(amp=0.05)),
    "finite extensibility": (dict(PRL, L_max=10.0), dict(amp=0.05)),
    "forcing + smoothed noise": (
        dict(PRL, log_conformation=True, forcing_amp=1e-3, forcing_length=0.02),
        dict(amp=0.01, smooth_length=0.02),
    ),
}


def environment():
    import cupy

    print(f"CuPy {cupy.__version__}")
    try:
        dev = cupy.cuda.Device()
        props = cupy.cuda.runtime.getDeviceProperties(dev.id)
        free, total = dev.mem_info
        name = (
            props["name"].decode()
            if isinstance(props["name"], bytes)
            else props["name"]
        )
        print(
            f"GPU {dev.id}: {name}, compute capability {dev.compute_capability}, "
            f"{free / 1e9:.1f} of {total / 1e9:.1f} GB free"
        )
        print(
            f"CUDA runtime {cupy.cuda.runtime.runtimeGetVersion()}, "
            f"driver {cupy.cuda.runtime.driverGetVersion()}"
        )
    except Exception as e:  # informational only
        print(f"(device query failed: {e})")
    major, minor = (int(x) for x in cupy.__version__.split(".")[:2])
    if (major, minor) < (13, 4):
        print("WARNING: CuPy < 13.4 predates Blackwell support; upgrade cupy-cuda12x")


def make(pk, pert, N, steps, gpu):
    p = Params(N=N, **pk)
    s = KRSolver(p, steps, gpu=gpu)
    C0 = steady_state(p)
    s.set_C(np.broadcast_to(C0[:, None, None], (4, N, N)).copy())
    s.perturb(seed=1, **pert)
    return s


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def agreement(N, steps, periods, tol):
    print(
        f"\n--- Agreement, CPU vs GPU: N = {N}, {steps} steps/period, {periods} periods ---"
    )
    ok = True
    for name, (pk, pert) in CASES.items():
        runs = []
        for gpu in (False, True):
            s = make(pk, pert, N, steps, gpu)
            for _ in range(int(periods * steps)):
                s.step()
            runs.append((s.C(), s.mean_C(), s.remap_loss))
        (Cc, mc, lc), (Cg, mg, lg) = runs
        fc = Cc[:3] - Cc[:3].mean(axis=(1, 2), keepdims=True)
        fg = Cg[:3] - Cg[:3].mean(axis=(1, 2), keepdims=True)
        d_fluct, d_mean = rel(fg, fc), rel(mg, mc)
        good = np.isfinite(Cg).all() and d_fluct < tol and d_mean < tol
        ok &= good
        print(
            f"  {name:26s} rms fluct {np.sqrt((fc**2).mean()):.3e}  "
            f"diff: fluct {d_fluct:.1e}, mean {d_mean:.1e}  "
            f"<Cxx> {mc[XX]:.6f}  {'ok' if good else 'MISMATCH'}"
        )
    print("  agreement:", "PASS" if ok else f"FAIL (tolerance {tol:g})")
    return ok


def time_steps(s, n, gpu):
    sync = s.xp.cuda.Device().synchronize if gpu else (lambda: None)
    for _ in range(2):
        s.step()  # warm-up: cuFFT plans, kernel compilation
    sync()
    t0 = time.perf_counter()
    for _ in range(n):
        s.step()
    sync()
    return (time.perf_counter() - t0) / n


def benchmark(Ns, cpu_max_N, n_steps, nonlog=False):
    import cupy

    pool = cupy.get_default_memory_pool()
    case = "PRL point, non-log" if nonlog else "PRL point, log"
    print(f"\n--- Benchmark: {case}, {n_steps} timed steps ---")
    print(
        f"  {'N':>5} {'GPU ms/step':>12} {'CPU ms/step':>12} {'speed-up':>9} {'GPU mem GB':>11}"
    )
    pk, pert = CASES[case]
    for N in Ns:
        pool.free_all_blocks()
        try:
            s = make(pk, pert, N, 1000, gpu=True)
            g = time_steps(s, n_steps, gpu=True)
            mem = pool.total_bytes() / 1e9
            del s
        except cupy.cuda.memory.OutOfMemoryError:
            print(f"  {N:5d}  out of GPU memory")
            break
        c = float("nan")
        if N <= cpu_max_N:
            c = time_steps(
                make(pk, pert, N, 1000, gpu=False), max(2, n_steps // 4), gpu=False
            )
        print(
            f"  {N:5d} {1000 * g:12.2f} {1000 * c:12.1f} {c / g:9.1f} {mem:11.2f}",
            flush=True,
        )
    print(
        "  CPU = one thread (as each sweep worker runs). A run's time is about "
        "ms/step x steps/period x periods."
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--N", default="128,256,512,1024,2048", help="benchmark grid sizes")
    ap.add_argument(
        "--cpu-max-N", type=int, default=512, help="largest N timed on the CPU"
    )
    ap.add_argument("--bench-steps", type=int, default=20)
    ap.add_argument("--agree-N", type=int, default=128)
    ap.add_argument("--agree-steps", type=int, default=1000, help="steps per KR period")
    ap.add_argument("--periods", type=float, default=1.0)
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--skip-agree", action="store_true")
    ap.add_argument(
        "--bench-nonlog",
        action="store_true",
        help="benchmark non-log conformation (the standard runs) instead of log",
    )
    a = ap.parse_args()
    environment()
    ok = True
    if not a.skip_agree:
        ok = agreement(a.agree_N, a.agree_steps, a.periods, a.tol)
    benchmark(
        [int(n) for n in a.N.split(",")], a.cpu_max_N, a.bench_steps, a.bench_nonlog
    )
    if not ok:
        raise SystemExit(
            "CPU and GPU disagree: do not use --gpu until this is resolved"
        )


if __name__ == "__main__":
    main()
