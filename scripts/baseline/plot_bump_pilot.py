"""Bump statistics of relu(mu_E) vs K and resolution, from one or more scan run directories.

Usage: python plot_bump_pilot.py <output png/pdf stem> <run dir> [<run dir> ...]
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def load(run_dirs):
    rows = []
    for d in run_dirs:
        with (Path(d) / "metrics.csv").open() as f:
            for r in csv.DictReader(f):
                r = {k: _num(v) for k, v in r.items()}
                r["run_dir"] = d
                rows.append(r)
    return rows


def cap_arrays(row, key):
    files = sorted((Path(row["run_dir"]) / "curves").glob(f"{row['tag']}_seed*.npz"))
    vals = [np.load(f)[f"cap_{key}"] for f in files if f"cap_{key}" in np.load(f)]
    return np.concatenate(vals) if vals else np.array([])


def main(stem, run_dirs):
    rows = load(run_dirs)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["K"], int(r["N"]))].append(r)
    Ks = sorted({k for k, _ in groups})
    Ns = sorted({n for _, n in groups})
    colors = plt.cm.plasma(np.linspace(0, 0.85, len(Ns)))
    panels = [
        ("drive_radius_sigma", "bump radius a / sigma_E (median)", True),
        ("drive_r2_parabola", "quadratic-fit R^2 (median)", False),
        ("drive_aspect", "axis ratio (median)", False),
        ("drive_caps_per_frame", "bumps per sigma_E^2 (x 1000)", True),
        ("active_fraction", "fraction of sheet with mu_E > 0", True),
        ("rate_e", "mean r_E", False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), constrained_layout=True)
    for ax, (key, label, logy) in zip(axes.flat, panels):
        for N, c in zip(Ns, colors):
            ks = [K for K in Ks if (K, N) in groups]
            vals = []
            for K in ks:
                v = np.array([g.get(key, np.nan) for g in groups[(K, N)]], float)
                if key == "drive_caps_per_frame":
                    sig = groups[(K, N)][0]["sigma_e"]
                    v = v * sig**2 * 1000          # box area is 1
                vals.append(v)
            m = [np.nanmean(v) for v in vals]
            s = [np.nanstd(v) for v in vals]
            gps = groups[(ks[0], N)][0]["grid_per_sigma"]
            ax.errorbar(ks, m, s, color=c, marker="o", ms=4, capsize=2, label=f"{gps:.0f} pts/sigma (N={N})")
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set(xlabel="K", title=label)
    # reference slope for the radius
    ax = axes.flat[0]
    kk = np.array([1e4, 1e7])
    ax.plot(kk, 0.8 * (kk / 1e4) ** (-1 / 8), "k--", lw=1, label="K^(-1/8)")
    ax.legend(fontsize=7)
    fig.savefig(f"{stem}.png", dpi=150)
    fig.savefig(f"{stem}.pdf")
    # radius and R^2 distributions at the finest grid available per K
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    kc = plt.cm.viridis(np.linspace(0, 0.9, len(Ks)))
    for K, c in zip(Ks, kc):
        N = max(n for k, n in groups if k == K)
        rad = cap_arrays(groups[(K, N)][0], "radius_sigma")
        r2 = cap_arrays(groups[(K, N)][0], "r2_parabola")
        if rad.size:
            axes[0].hist(rad, bins=np.linspace(0, 2, 41), histtype="step", density=True, color=c,
                         label=f"K={K:g} (N={N}, {rad.size} bumps)")
        if np.isfinite(r2).any():
            axes[1].hist(1 - r2[np.isfinite(r2)], bins=np.logspace(-4, 0, 41), histtype="step",
                         density=True, color=c)
    axes[0].set(xlabel="bump radius a / sigma_E", ylabel="density", title="all bumps, all frames")
    axes[1].set(xscale="log", xlabel="1 - R^2 of quadratic fit", title="fit residual (bumps >= 6 px)")
    axes[0].legend(fontsize=7)
    fig.savefig(f"{stem}_distributions.png", dpi=150)
    fig.savefig(f"{stem}_distributions.pdf")
    print("saved", stem)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
