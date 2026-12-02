"""Fast FFT-based simulator for the local 2D E/I ReLU rate network.

Model (identical to src/local.py):

    tau_a dr_a/dt = -r_a + relu( sqrt(K) * ( u_a + sum_b J[a,b] * (g_b * r_b) ) )

on the periodic unit square discretized on an N x N grid.

Differences from src/local.py:
  * kernels are built once and applied in Fourier space (rfft2), so one
    right-hand-side evaluation costs O(N^2 log N) instead of O(N^4);
  * state stays on the device for the whole run;
  * a leading batch dimension B runs independent seeds together;
  * time stepping is forward Euler ('euler', as in src/local.py) or classical
    Runge-Kutta ('rk4'). The linearized network has weakly damped modes with
    |Im lambda| ~ sqrt(K)/tau; forward Euler amplifies them spuriously unless
    dt << tau/sqrt(K), RK4 does not for dt * |lambda|max < 2.8.

Kernel choice:
  'legacy'   : the construction in src/local.py, which sums the Gaussian over
               shifts of k = -ceil(10 sigma)..ceil(10 sigma) grid points. Its 1D
               sum is 2*ceil(10 sigma)+1 (3 for sigma <= 0.1), so the 2D kernel
               sums to 9 and is additionally blurred by a 3-point box filter.
  'periodic' : Gaussian summed over periodic images, normalized to sum 1.
"""

from __future__ import annotations

import numpy as np
import torch


def gaussian_weights_1d(N: int, sigma: float, kernel: str = "periodic") -> np.ndarray:
    """1D kernel weights, centered at index (N-1)//2."""
    dx = 1.0 / N
    x = np.arange(-(N - 1) // 2, (N - 1) // 2 + 1)
    m = int(np.ceil(10 * sigma))
    if kernel == "legacy":
        shifts = np.arange(-m, m + 1)
        w = np.sum(dx * (2 * np.pi * sigma**2) ** -0.5
                   * np.exp(-0.5 * (dx * (x[:, None] + shifts)) ** 2 / sigma**2), axis=1)
    elif kernel == "periodic":
        images = np.arange(-(m + 1), m + 2)
        d = dx * x[:, None] + images[None, :]
        w = np.exp(-0.5 * d**2 / sigma**2).sum(axis=1)
        w = w / w.sum()
    else:
        raise ValueError(f"Unknown kernel: {kernel}")
    return w


def kernel_2d(N: int, sigma: float, kernel: str = "periodic") -> np.ndarray:
    w = gaussian_weights_1d(N, sigma, kernel)
    return np.outer(w, w)


def kernel_rfft(N, sigma, kernel, device, dtype) -> torch.Tensor:
    """rfft2 of the kernel with its center moved to index (0, 0)."""
    g = np.fft.ifftshift(kernel_2d(N, sigma, kernel))
    cplx = torch.complex64 if dtype == torch.float32 else torch.complex128
    return torch.fft.rfft2(torch.tensor(g, dtype=torch.float64)).to(device=device, dtype=cplx)


def linear_spectrum(K, J, tau, sigma, k):
    """Eigenvalues (1/s) of the network linearized around the all-active uniform state,
    for each wave number in k (radians per unit length). Returns array (len(k), 2)."""
    J = np.asarray(J, float)
    T_inv = np.diag(1.0 / np.asarray(tau, float))
    out = []
    for kk in np.atleast_1d(k):
        G = np.diag([np.exp(-0.5 * (kk * sigma[0]) ** 2), np.exp(-0.5 * (kk * sigma[1]) ** 2)])
        out.append(np.linalg.eigvals(T_inv @ (-np.eye(2) + np.sqrt(K) * J @ G)))
    return np.array(out)


def max_rate(K, J, tau, sigma, N) -> float:
    """Largest |lambda| over the wave numbers present on an N x N grid."""
    k = 2 * np.pi * np.linspace(0, N / np.sqrt(2), 400)
    return float(np.abs(linear_spectrum(K, J, tau, sigma, k)).max())


class Relu2D:
    """Batched simulator. State tensors have shape (B, N, N)."""

    def __init__(self, N, K, J, tau, u, sigma, dt, kernel="periodic", method="rk4",
                 device=None, dtype=torch.float32):
        if N % 2 != 1:
            raise ValueError("N must be odd")
        if method not in ("euler", "rk4"):
            raise ValueError(method)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype, self.N, self.dt, self.method = dtype, N, float(dt), method
        self.J = np.asarray(J, float)
        self.u = np.asarray(u, float)
        self.sK = float(np.sqrt(K))
        self.ge = kernel_rfft(N, sigma[0], kernel, self.device, dtype)
        self.gi = kernel_rfft(N, sigma[1], kernel, self.device, dtype)
        self.inv_tau = (1.0 / float(tau[0]), 1.0 / float(tau[1]))

    def local_fields(self, re, ri):
        """(g_e * r_e, g_i * r_i)."""
        s = (self.N, self.N)
        return (torch.fft.irfft2(self.ge * torch.fft.rfft2(re), s=s),
                torch.fft.irfft2(self.gi * torch.fft.rfft2(ri), s=s))

    def inputs(self, re, ri):
        """Total inputs sqrt(K)(u + J g*r) to E and I."""
        le, li = self.local_fields(re, ri)
        J, sK = self.J, self.sK
        mue = sK * (self.u[0] + J[0, 0] * le + J[0, 1] * li)
        mui = sK * (self.u[1] + J[1, 0] * le + J[1, 1] * li)
        return mue, mui

    def rhs(self, re, ri):
        mue, mui = self.inputs(re, ri)
        return (self.inv_tau[0] * (torch.relu(mue) - re),
                self.inv_tau[1] * (torch.relu(mui) - ri))

    def step(self, re, ri):
        dt = self.dt
        if self.method == "euler":
            fe, fi = self.rhs(re, ri)
            return re + dt * fe, ri + dt * fi
        k1e, k1i = self.rhs(re, ri)
        k2e, k2i = self.rhs(re + 0.5 * dt * k1e, ri + 0.5 * dt * k1i)
        k3e, k3i = self.rhs(re + 0.5 * dt * k2e, ri + 0.5 * dt * k2i)
        k4e, k4i = self.rhs(re + dt * k3e, ri + dt * k3i)
        return (re + dt / 6 * (k1e + 2 * k2e + 2 * k3e + k4e),
                ri + dt / 6 * (k1i + 2 * k2i + 2 * k3i + k4i))

    def to_state(self, x):
        if isinstance(x, torch.Tensor):
            x = x.to(device=self.device, dtype=self.dtype)
        else:
            x = torch.as_tensor(np.asarray(x), dtype=self.dtype, device=self.device)
        return x[None] if x.ndim == 2 else x

    @torch.no_grad()
    def run(self, re, ri, nsteps, record_every=0, callback=None):
        """Advance nsteps; every `record_every` steps call callback(index, re, ri)."""
        re, ri = self.to_state(re), self.to_state(ri)
        for n in range(1, nsteps + 1):
            re, ri = self.step(re, ri)
            if record_every and callback is not None and n % record_every == 0:
                callback(n // record_every - 1, re, ri)
        return re, ri
