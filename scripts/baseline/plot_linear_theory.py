"""Linear stability of the uniform balanced state, time-stepping stability, and the
legacy-vs-normalized kernel. Usage: python plot_linear_theory.py <output directory>"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root))

from src.fast_relu2d import gaussian_weights_1d, linear_spectrum

J = np.array([[1.0, -4.0], [2.0, -2.0]])
TAU = (0.01, 0.02)
SIG = (0.05, 0.05 * np.sqrt(2))


def amplification(z, method):
    if method == "euler":
        return np.abs(1 + z)
    return np.abs(1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24)


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    k = np.linspace(0, 200, 2001)
    Ks = [100, 1e3, 8100, 1e5, 1e6]
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(Ks)))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for K, c in zip(Ks, colors):
        lam = linear_spectrum(K, J, TAU, SIG, k)
        ax[0].plot(k * SIG[0], lam.real.max(1) * TAU[0], color=c, label=f"K={K:g}")
        dts = np.logspace(-6.5, -3.5, 60)
        dec = lam.ravel()[lam.ravel().real < 0]
        for method, ls in (("euler", "-"), ("rk4", "--")):
            g = [np.log(amplification(dt * dec, method).max()) / dt for dt in dts]
            ax[1].plot(dts, np.maximum(g, 1e-1), color=c, ls=ls)
        ax[1].scatter([1e-4], [max(np.log(amplification(1e-4 * dec, "euler").max()) / 1e-4, 1e-1)],
                      color=c, zorder=3)
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set(xlabel=r"$k\sigma_E$", ylabel=r"max Re $\lambda(k)\,\tau_E$",
              title="Linear stability of the uniform balanced state", xlim=(0, 6))
    ax[0].legend(fontsize=8)
    ax[1].set(xscale="log", yscale="log", xlabel="dt (s)",
              ylabel="spurious growth rate of decaying modes (1/s)",
              title="Time-stepping error: Euler (solid) vs RK4 (dashed)\n(dots: dt = 1e-4 used so far)")
    # kernel symbols
    N = 31
    kk = np.fft.fftfreq(N) * N
    for kind, ls in (("periodic", "-"), ("legacy", "--")):
        w = np.fft.ifftshift(gaussian_weights_1d(N, SIG[0], kind))
        sym = np.fft.fft(w).real
        order = np.argsort(kk)
        ax[2].plot(2 * np.pi * kk[order] * SIG[0], sym[order], ls=ls, marker="o", ms=3,
                   label=f"{kind}, sum={w.sum():.2f}")
    ax[2].plot(2 * np.pi * kk[np.argsort(kk)] * SIG[0],
               3 * np.exp(-0.5 * (2 * np.pi * np.sort(kk) * SIG[0]) ** 2), color="gray", lw=0.8,
               label="3 x Gaussian (pure rescaling)")
    ax[2].set(xlabel=r"$k\sigma_E$", ylabel="1D kernel Fourier symbol",
              title=f"Kernel in Fourier space (N={N}, sigma_E={SIG[0]})")
    ax[2].legend(fontsize=8)
    fig.savefig(out / "linear_theory.pdf")
    fig.savefig(out / "linear_theory.png", dpi=150)
    print("saved", out / "linear_theory.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
