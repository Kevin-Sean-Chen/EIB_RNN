"""Plot the output of scan_resolution_scaling.py.

Usage: python scripts/baseline/plot_resolution_scaling.py <run directory>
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

METRICS = [
    ("rate_e", "mean E rate"),
    ("temporal_std_e", "temporal std of r_E"),
    ("active_fraction", "fraction of active E sites"),
    ("cancellation", "E-current cancellation"),
    ("corr_length_sigma", "spatial corr. length / sigma_e"),
    ("peak_k_sigma", "peak wave number x sigma_e"),
    ("corr_time", "temporal corr. time (s)"),
    ("peak_frequency", "peak temporal frequency (Hz)"),
    ("pr_fourier_per_sigma2", "Fourier PR x sigma_e^2"),
    ("pr_sample_per_site", "sample PR / N^2 (Fig. 1 def.)"),
    ("chi", "synchrony chi"),
    ("chi_x_sqrt_area", "chi / sigma_e  (~ chi sqrt(#bumps))"),
    ("bump_r2_parabola", "r_E bump R^2: parabola (solid), Gaussian (dashed)"),
    ("bump_radius_sigma", "r_E bump radius / sigma_e (parabola fit)"),
    ("drive_r2_parabola", "relu(mu_E) bump, 2D fit R^2: quadratic (solid), Gaussian (dashed)"),
    ("drive_r2_parabola_p10", "relu(mu_E) bump: 10th percentile of quadratic R^2"),
    ("drive_radius_sigma", "relu(mu_E) bump radius / sigma_e"),
    ("drive_pixels_per_cap", "pixels per bump (median)"),
    ("drive_aspect", "bump axis ratio (1 = circular)"),
    ("drive_peak", "bump peak of mu_E (median)"),
    ("drive_curvature", "bump curvature |mu_E''| sigma_e^2 (median)"),
    ("drive_resolved_fraction", "fraction of bumps with >= 6 pixels"),
    ("drive_caps_per_frame", "bumps per frame"),
]
PAIRS = {"bump_r2_parabola": "bump_r2_gaussian", "drive_r2_parabola": "drive_r2_gaussian"}
XAXIS = {
    "resolution": ("grid_per_sigma", "grid points per sigma_e  (sigma_e N)"),
    "many_bumps": ("box_per_sigma", "box size / sigma_e"),
}


def read_rows(run_dir: Path):
    run_dir = Path(run_dir)
    with (run_dir / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            try:
                d[k] = float(v)
            except ValueError:
                d[k] = v
        d["run_dir"] = run_dir
        out.append(d)
    return out


def grouped(rows, family):
    groups = defaultdict(list)
    for r in rows:
        if r["family"] == family:
            groups[(r["K"], int(r["N"]))].append(r)
    return groups


def plot_metrics(rows, family, out_dir):
    groups = grouped(rows, family)
    if not groups:
        return
    xkey, xlabel = XAXIS[family]
    Ks = sorted({k for k, _ in groups})
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(Ks)))
    metrics = [(k, l) for k, l in METRICS if k in next(iter(groups.values()))[0]]
    ncol = 5
    nrow = int(np.ceil(len(metrics) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), constrained_layout=True)
    for ax, (key, label) in zip(axes.flat, metrics):
        for K, c in zip(Ks, colors):
            Ns = sorted(N for k, N in groups if k == K)
            x = np.array([groups[(K, N)][0][xkey] for N in Ns])
            for mkey, ls in [(key, "-")] + ([(PAIRS[key], "--")] if key in PAIRS else []):
                if mkey not in groups[(K, Ns[0])][0]:
                    continue
                vals = np.array([[r[mkey] for r in groups[(K, N)]] for N in Ns], float)
                m, s = np.nanmean(vals, 1), np.nanstd(vals, 1)
                ax.errorbar(x, m, s, color=c, ls=ls, marker="o", ms=3, capsize=2,
                            label=f"K={K:g}" if ls == "-" else None)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_title(label, fontsize=9)
    for ax in list(axes.flat)[len(metrics):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"{family.replace('_', ' ')} limit (mean +- std over seeds)")
    save(fig, out_dir / f"metrics_{family}")


def plot_curves(run_dir, rows, family, out_dir):
    groups = grouped(rows, family)
    if not groups:
        return
    Ks = sorted({k for k, _ in groups})
    fig, axes = plt.subplots(len(Ks), 5, figsize=(21, 3.3 * len(Ks)), squeeze=False,
                             constrained_layout=True)
    for i, K in enumerate(Ks):
        Ns = sorted(N for k, N in groups if k == K)
        colors = plt.cm.plasma(np.linspace(0, 0.85, len(Ns)))
        for N, c in zip(Ns, colors):
            r0 = groups[(K, N)][0]
            sig = r0["sigma_e"]
            files = sorted((Path(r0["run_dir"]) / "curves").glob(f"{r0['tag']}_seed*.npz"))
            data = [np.load(f) for f in files]
            if not data:
                continue
            lab = f"N={N}, {r0['grid_per_sigma']:.1f} pts/sigma, L/sigma={1 / sig:.0f}"
            corr = np.mean([d["spatial_correlation"] for d in data], 0)
            axes[i, 0].plot(data[0]["distance"] / sig, corr, color=c, label=lab)
            pk = np.mean([d["spatial_power"] for d in data], 0)
            ksig = 2 * np.pi * data[0]["wave_number"] * sig
            dk = 2 * np.pi * sig  # shell width in k sigma units -> plot a density
            axes[i, 1].plot(ksig, pk / dk, color=c)
            acf = np.mean([d["temporal_correlation"] for d in data], 0)
            axes[i, 2].plot(data[0]["lag"] * 1e3, acf, color=c)
            prof = np.nanmean([d["profile"] for d in data], 0)
            axes[i, 3].plot(data[0]["profile_d"], prof, color=c)
            if "cap_profile" in data[0]:
                dprof = np.nanmean([d["cap_profile"] for d in data], 0)
                axes[i, 4].plot(data[0]["cap_profile_d"], dprof, color=c, marker=".")
        axes[i, 0].set(xlim=(0, 8), xlabel="distance / sigma_e", ylabel=f"K={K:g}\nspatial corr.")
        axes[i, 1].set(xlim=(0, 6), xlabel="k sigma_e", ylabel="P(k) density")
        axes[i, 2].set(xlabel="lag (ms)", ylabel="temporal ACF")
        axes[i, 3].set(xlabel="distance from peak / sigma_e", ylabel="r_E / peak", ylim=(-0.05, 1.05))
        dd = np.linspace(0, 1.3, 100)
        axes[i, 4].plot(dd, np.maximum(1 - dd**2, 0), "k--", lw=1, label="paraboloid cap")
        axes[i, 4].set(xlabel="elliptic distance from max (fit; 1 = edge)", ylabel="relu(mu_E) / fitted max",
                       ylim=(-0.05, 1.05), xlim=(0, 1.3))
        axes[i, 4].legend(fontsize=7)
        axes[i, 0].legend(fontsize=6)
    fig.suptitle(f"{family.replace('_', ' ')}: curves (seed-averaged)")
    save(fig, out_dir / f"curves_{family}")


def plot_examples(run_dir, rows, family, out_dir):
    groups = grouped(rows, family)
    if not groups:
        return
    Ks = sorted({k for k, _ in groups})
    Ns = sorted({N for _, N in groups})
    fig, axes = plt.subplots(len(Ks), len(Ns), figsize=(2.6 * len(Ns), 2.6 * len(Ks)),
                             squeeze=False, constrained_layout=True)
    for i, K in enumerate(Ks):
        for j, N in enumerate(Ns):
            ax = axes[i, j]
            ax.set_xticks([]), ax.set_yticks([])
            if (K, N) not in groups:
                ax.axis("off")
                continue
            f = Path(groups[(K, N)][0]["run_dir"]) / "curves" / f"{groups[(K, N)][0]['tag']}_example.npz"
            if f.exists():
                ax.imshow(np.load(f)["excitatory"], cmap="magma", origin="lower")
            ax.set_title(f"K={K:g} N={N}\nsigma_e={groups[(K, N)][0]['sigma_e']:.4f}", fontsize=7)
    fig.suptitle(f"{family.replace('_', ' ')}: example r_E frames (first recorded frame)")
    save(fig, out_dir / f"examples_{family}")


def save(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=150)
    plt.close(fig)


def plot_run(run_dir: Path, extra_dirs=(), out_dir=None):
    """Plot one run directory, optionally merged with others (rows are concatenated)."""
    run_dir = Path(run_dir)
    rows = read_rows(run_dir)
    for d in extra_dirs:
        rows += read_rows(Path(d))
    out_dir = Path(out_dir) if out_dir else run_dir / "figures"
    out_dir.mkdir(exist_ok=True)
    for family in XAXIS:
        plot_metrics(rows, family, out_dir)
        plot_curves(run_dir, rows, family, out_dir)
        plot_examples(run_dir, rows, family, out_dir)
    print(f"Figures saved to {out_dir}")


if __name__ == "__main__":
    # plot_resolution_scaling.py <run dir> [<more run dirs> ...] [--out <dir>]
    args = sys.argv[1:]
    out = None
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        args = args[:i] + args[i + 2:]
    plot_run(Path(args[0]), args[1:], out)
