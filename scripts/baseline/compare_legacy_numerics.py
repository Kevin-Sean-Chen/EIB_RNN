"""How much do the old numerics change the Figure 1 metrics?

At the Figure 1 setting (N = 31, sigma_E = 0.05, tau = (0.01, 0.02), u = (10, 0)) compare
  original : legacy kernel, forward Euler, dt = 1e-4          (what Figure 1 uses)
  legacy   : legacy kernel, RK4 with dt from the linear spectrum (time-step error removed)
  periodic : normalized kernel at K_eff = 81 K, RK4             (kernel blur also removed)
for K in Figure 1's K values, and several seeds.

Usage: python compare_legacy_numerics.py <output directory> [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root))

import torch

from src.analysis.spontaneous import (participation_dimension, radial_spatial_correlation,
                                      temporal_autocorrelation)
from src.fast_relu2d import Relu2D, max_rate

J = ((1.0, -4.0), (2.0, -2.0))
U = (10.0, 0.0)
TAU = (0.01, 0.02)
N = 31
SIG = (0.05, 0.05 * np.sqrt(2))
SAMPLE = 5e-4


def threshold(axis, curve):
    idx = np.flatnonzero(np.isfinite(curve) & (curve <= np.exp(-1)))
    return float(axis[idx[0]]) if idx.size else float(axis[-1])


def simulate(K, kernel, method, dt, seeds, init_time, record_time, device):
    """Run all seeds as one batch; return one metrics dict per seed."""
    sim = Relu2D(N, K, J, TAU, U, SIG, dt, kernel=kernel, method=method, device=device,
                 dtype=torch.float64)
    spf = max(1, round(SAMPLE / dt))
    r0 = -np.linalg.inv(np.array(J)) @ np.array(U)
    re0, ri0 = [], []
    for seed in seeds:
        rng = np.random.RandomState(seed)
        re0.append(r0[0] + 0.05 * rng.rand(N, N))
        ri0.append(r0[1] + 0.08 * rng.rand(N, N))
    re, ri = sim.to_state(np.stack(re0)), sim.to_state(np.stack(ri0))
    re, ri = sim.run(re, ri, round(init_time / SAMPLE) * spf)
    frames, drive = [], []

    def grab(i, a, b):
        frames.append(a.cpu().numpy())
        drive.append(sim.inputs(a, b)[0].cpu().numpy())

    sim.run(re, ri, round(record_time / SAMPLE) * spf, spf, grab)
    Xall = np.stack(frames, -1)
    Mall = np.stack(drive, -1)
    out = []
    for i in range(len(seeds)):
        X, M = Xall[i], Mall[i]
        d, c = radial_spatial_correlation(X)
        lag, acf = temporal_autocorrelation(X, SAMPLE, round(0.25 / SAMPLE))
        out.append(dict(rate_e=float(X.mean()), temporal_std=float(X.std(-1).mean()),
                        active_fraction=float((M > 0).mean()),
                        dimension_per_site=participation_dimension(X) / N**2,
                        corr_length=threshold(d, c), corr_time=threshold(lag, acf),
                        finite=bool(np.isfinite(X).all())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--device", default=None)
    ap.add_argument("--K", nargs="*", type=float, default=[1.0, 100.0, 10000.0])
    ap.add_argument("--seeds", nargs="*", type=int, default=[7, 11, 19])
    ap.add_argument("--init-time", type=float, default=0.5)
    ap.add_argument("--record-time", type=float, default=2.0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for K in args.K:
        for name, kernel, method, Keff in (("original", "legacy", "euler", K),
                                           ("legacy", "legacy", "rk4", K),
                                           ("periodic", "periodic", "rk4", 81 * K)):
            if method == "euler":
                dt = 1e-4
            else:
                lam = max_rate(81 * K, J, TAU, SIG, N)  # legacy gain 9 -> sqrt(81 K)
                dt = SAMPLE / int(np.ceil(SAMPLE * lam / 0.5))
            rs = simulate(Keff, kernel, method, dt, args.seeds, args.init_time,
                          args.record_time, args.device)
            for r, seed in zip(rs, args.seeds):
                r.update(K=K, version=name, seed=seed, dt=dt)
                results.append(r)
                print(json.dumps(r), flush=True)
    (args.out / "legacy_comparison.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
