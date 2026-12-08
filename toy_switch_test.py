"""Toy test of continue_kr.py --switch on a map with a known pitchfork at Z = 20."""
import dataclasses, math, os, shutil, sys
import numpy as np
import continue_kr as ck

LC = 20.0
SH = (4, 4, 4)
g = np.indices((4, 4))
e1 = np.zeros(SH); e1[0] = np.cos(2 * np.pi * g[0] / 4); e1 /= np.linalg.norm(e1)
e2 = np.zeros(SH); e2[1] = np.sin(2 * np.pi * g[1] / 4); e2 /= np.linalg.norm(e2)

@dataclasses.dataclass
class P:
    tau_R: float

def A0(lam): return 0.1 + 0.001 * lam

class ToyMap:
    eps_p = 0.962
    def __init__(self, p, steps):
        self.lam = 1 / (3 * p.tau_R); self.evals = 0
    def project(self, x): return x
    def translations(self, x): return [np.zeros_like(x), np.zeros_like(x)]
    def __call__(self, x):
        self.evals += 1
        mean = x.mean(axis=(1, 2), keepdims=True)
        f = x - mean
        a, b = np.sum(f * e1), np.sum(f * e2)
        r = f - a * e1 - b * e2
        a2 = a + 0.5 * (A0(self.lam) + b * b - a)
        b2 = b + 0.5 * ((self.lam - LC) * b - b ** 3)
        return (0.5 * mean + 0.5) + a2 * e1 + b2 * e2 + 0.3 * r

def state(lam, b):
    return 1.0 + (A0(lam) + b * b) * e1 + b * e2

ck.PeriodMap = ToyMap
ck.load_newton = lambda folder: ({}, P(tau_R=1 / (3 * 25.0)), 10, state(25.0, 0.0), 0.0)
shutil.rmtree("toy_old", ignore_errors=True); shutil.rmtree("toy_new", ignore_errors=True)
os.makedirs("toy_old/points")
lb = 20.05
np.savez("toy_old/points/point_005.npz", C=state(lb, 0.0) + 1e-4 * e1, lam=lb)
sys.argv = ["continue_kr.py", "--from", "x", "--param", "Z", "--switch", "toy_old:5", "--switch-eigs", "8",
            "--ds", "0.5", "--ds-max", "1.0", "--max-points", "10", "--after-fold", "4", "--stop", "19", "30", "--out", "toy_new", "--tol", "1e-9"]
ck.main()
import csv
err = []
for r in csv.DictReader(open("toy_new/branch.csv")):
    d = np.load(f"toy_new/points/point_{int(r['point']):03d}.npz"); x, lam = d["C"], float(d["lam"])
    b = float(np.sum((x - x.mean(axis=(1, 2), keepdims=True)) * e2))
    exact = math.sqrt(max(lam - LC, 0))
    print(f"point {r['point']}: Z {lam:.4f}, b {b:+.5f}, exact +-{exact:.5f}")
    if int(r["point"]) > 0: err.append(abs(abs(b) - exact))
print("max error on the new branch:", max(err))
