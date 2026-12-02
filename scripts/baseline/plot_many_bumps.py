"""Compact many-bump-limit figure: intensive quantities vs box size / sigma_E.

Usage: python plot_many_bumps.py <output stem> <run dir> [<run dir> ...]
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_resolution_scaling import read_rows  # noqa: E402

PANELS = [
    ("density", "bumps per $\\sigma_E^2$ ($\\times10^3$)", lambda r: r["drive_caps_per_frame"] * r["sigma_e"] ** 2 * 1e3),
    ("rate", "mean $r_E$", lambda r: r["rate_e"]),
    ("active", "area fraction with $\\mu_E>0$", lambda r: r["active_fraction"]),
    ("radius", "bump radius $a/\\sigma_E$ (median)", lambda r: r["drive_radius_sigma"]),
    ("r2", "quadratic-fit $R^2$: median (o), 10th pct. (x)", lambda r: r["drive_r2_parabola"]),
    ("curv", "curvature $\\kappa\\,\\sigma_E^2/\\sqrt{K}$ (median)", lambda r: r["drive_curvature"] / np.sqrt(r["K"])),
    ("peak", "bump peak $\\mu_{\\max}$ (median)", lambda r: r["drive_peak"]),
    ("chi", "synchrony $\\chi\\times L/\\sigma_E$", lambda r: r["chi"] * r["box_per_sigma"]),
    ("corr", "$r_E$ correlation length / $\\sigma_E$", lambda r: r["corr_length_sigma"]),
    ("pr", "Fourier PR $\\times\\,\\sigma_E^2$ (dimension per area)", lambda r: r["pr_fourier_per_sigma2"]),
]


def main(stem, run_dirs):
    rows = []
    for d in run_dirs:
        if (Path(d) / "metrics.csv").exists():
            rows += [r for r in read_rows(Path(d)) if r["family"] == "many_bumps"]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["K"], int(r["N"]))].append(r)
    Ks = sorted({k for k, _ in groups})
    colors = plt.cm.viridis(np.linspace(0.1, 0.8, len(Ks)))
    fig, axes = plt.subplots(2, 5, figsize=(19, 7), constrained_layout=True)
    for ax, (key, label, f) in zip(axes.flat, PANELS):
        for K, c in zip(Ks, colors):
            Ns = sorted(n for k, n in groups if k == K)
            x = np.array([groups[(K, n)][0]["box_per_sigma"] for n in Ns])
            v = [np.array([f(r) for r in groups[(K, n)]], float) for n in Ns]
            ax.errorbar(x, [np.nanmean(a) for a in v], [np.nanstd(a) for a in v], color=c,
                        marker="o", ms=4, capsize=2, label=f"K={K:g}")
            if key == "r2":
                p10 = [np.nanmean([r["drive_r2_parabola_p10"] for r in groups[(K, n)]]) for n in Ns]
                ax.plot(x, p10, color=c, marker="x", ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("box size $L/\\sigma_E$")
        ax.set_title(label, fontsize=10)
    axes.flat[0].legend()
    fig.suptitle("Many-bump limit: $\\sigma_E\\to0$ at 20 grid points per $\\sigma_E$ "
                 "(mean $\\pm$ std over 3 seeds)")
    fig.savefig(f"{stem}.png", dpi=150)
    fig.savefig(f"{stem}.pdf")
    print("saved", stem)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
