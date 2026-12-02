"""Resolution (N -> inf) and many-bump (sigma -> 0) scaling of spontaneous activity.

Metrics follow the Figure 1 definitions in src/analysis/spontaneous.py, but are
accumulated on the fly from the simulator state so no (N, N, T) array is kept:

  * spatial power P(k) and radial spatial correlation (per-frame spatial centering,
    time-averaged power), correlation length at exp(-1);
  * site-wise temporal autocorrelation and temporal spectrum P(f), computed on a
    random subset of sites (an unbiased estimate of the all-site average);
  * participation dimension: (a) sample PR of time-centered activity from stored
    frames (as in Figure 1, limited by the number of frames), and (b) Fourier PR,
    the PR of the translation-invariant covariance, whose eigenvalues are the
    per-wave-vector temporal variances (the large-T limit of (a));
  * E-current balance (same quantities as current_balance);
  * global synchrony chi = std_t(spatial mean) / sqrt(mean_x var_t r);
  * bump shape: radial profiles around local maxima of r_E and of the instantaneous
    drive relu(mu_E) (the active cap), each fitted by a parabola and by a
    Gaussian over the active core.

Lengths are reported both in box units and in units of sigma_e.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.ndimage import find_objects, label, maximum_filter

from src.analysis.spontaneous import temporal_autocorrelation, temporal_spectrum
from src.fast_relu2d import Relu2D, max_rate


@dataclass
class ScalingPoint:
    """One simulation condition (all seeds are run as one batch)."""

    N: int
    sigma_e: float
    K: float
    sigma_ratio: float = float(np.sqrt(2))
    J: tuple = ((1.0, -4.0), (2.0, -2.0))
    u: tuple = (10.0, 0.0)
    tau: tuple = (0.01, 0.02)
    kernel: str = "periodic"
    method: str = "rk4"
    dt: float | None = None          # None: chosen from the linear spectrum
    cfl: float = 0.5                 # target dt * |lambda|max when dt is None
    sample_interval: float = 5e-4    # seconds between recorded frames
    init_time: float = 0.5
    record_time: float = 2.0
    seeds: tuple = (7, 11, 19)
    device: str | None = None
    timeseries_sites: int = 4096
    pr_max_bytes: float = 4e9        # GPU memory budget for frames used by sample PR
    profile_frames: int = 40         # frames used for bump-shape analysis
    spectrum_window_samples: int = 1000
    max_lag_seconds: float = 0.25
    extra: dict = field(default_factory=dict)

    @property
    def sigma(self):
        return (self.sigma_e, self.sigma_e * self.sigma_ratio)

    def resolved_dt(self) -> tuple[float, int]:
        """Return (dt, steps per recorded frame)."""
        if self.dt is not None:
            steps = max(1, round(self.sample_interval / self.dt))
        else:
            lam = max_rate(self.K, self.J, self.tau, self.sigma, self.N)
            steps = max(1, int(np.ceil(self.sample_interval * lam / self.cfl)))
        return self.sample_interval / steps, steps


def _radial_labels(N):
    axis = np.minimum(np.arange(N), N - np.arange(N))
    radius = np.sqrt(axis[:, None] ** 2 + axis[None, :] ** 2)
    return np.floor(radius + 0.5).astype(int)


def _threshold(axis, curve, level=np.exp(-1.0)):
    idx = np.flatnonzero(np.isfinite(curve) & (curve <= level))
    if not idx.size:
        return float("nan")
    i = idx[0]
    if i == 0:
        return float(axis[0])
    # linear interpolation between the bracketing samples
    x0, x1, y0, y1 = axis[i - 1], axis[i], curve[i - 1], curve[i]
    return float(x0 + (y0 - level) * (x1 - x0) / (y0 - y1))


def _fit_r2(y, yhat):
    ss = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - yhat) ** 2) / ss) if ss > 0 else float("nan")


def bump_profiles(frame: np.ndarray, sigma_grid: float, bin_width: float = 0.1,
                  max_radius: float = 3.0):
    """Per-peak azimuthal profiles r(d)/r_peak, d in units of sigma_e.

    Returns (bin centers, profiles of shape (peaks, bins))."""
    N = frame.shape[0]
    size = 2 * int(np.ceil(sigma_grid)) + 1
    peaks = (frame == maximum_filter(frame, size=size, mode="wrap")) & (frame > frame.mean())
    py, px = np.nonzero(peaks)
    if py.size == 0:
        return None, None
    R = int(min(np.ceil(max_radius * sigma_grid), (N - 1) // 2))
    off = np.arange(-R, R + 1)
    dy, dx = np.meshgrid(off, off, indexing="ij")
    dist = np.sqrt(dy**2 + dx**2) / sigma_grid
    nb = int(np.ceil(max_radius / bin_width))
    b = np.minimum((dist / bin_width).astype(int), nb).ravel()
    vals = frame[(py[:, None, None] + dy) % N, (px[:, None, None] + dx) % N]
    vals = vals.reshape(py.size, -1) / frame[py, px][:, None]
    counts = np.bincount(b, minlength=nb + 1)[:nb]
    prof = np.zeros((py.size, nb + 1))
    np.add.at(prof, (slice(None), b), vals)
    prof = prof[:, :nb]
    valid = counts > 0
    centers = (np.arange(nb) + 0.5) * bin_width
    return centers[valid], prof[:, valid] / counts[valid]


def fit_bump(centers, profile, floor=0.05):
    """Fit the monotone core (profile > floor) by a - b d^2 and by A exp(-d^2/2s^2)."""
    if profile is None or len(profile) < 3:
        return dict(r2_parabola=np.nan, r2_gaussian=np.nan, radius=np.nan)
    end = len(profile)
    for i in range(1, len(profile)):
        if profile[i] <= floor or profile[i] > profile[i - 1] + 1e-12:
            end = i
            break
    d, y = centers[:end], profile[:end]
    if d.size < 3:
        return dict(r2_parabola=np.nan, r2_gaussian=np.nan, radius=np.nan)
    A = np.vstack([np.ones_like(d), d**2]).T
    (a, c), *_ = np.linalg.lstsq(A, y, rcond=None)
    r2p = _fit_r2(y, a + c * d**2)
    (la, lc), *_ = np.linalg.lstsq(A, np.log(np.maximum(y, 1e-12)), rcond=None)
    r2g = _fit_r2(y, np.exp(la + lc * d**2))
    radius = float(np.sqrt(a / -c)) if c < 0 and a > 0 else np.nan
    return dict(r2_parabola=r2p, r2_gaussian=r2g, radius=radius)


CAP_BINS = np.linspace(0, 1.3, 27)


def cap_fits(mu: np.ndarray, sigma_grid: float, min_pixels: int = 6):
    """Fit each bump {mu > 0} of relu(mu) by a 2D quadratic.

    mu is the input inside the ReLU (sqrt(K) included). Each connected component of
    mu > 0 that does not touch the array edge is one cap. On the cap pixels mu is fitted
    by a general quadratic c0 + c1 x + c2 y + c3 x^2 + c4 xy + c5 y^2 (an elliptic
    paraboloid when the cap is a smooth maximum), and by exp(quadratic) (a Gaussian).

    Returns a list of dicts (one per cap) and the cap profiles mu/mu_max binned in the
    elliptic distance d defined by the fitted quadratic (d = 1 on the fitted boundary)."""
    labels, n = label(mu > 0)
    out, profiles = [], []
    N = mu.shape[0]
    for idx, sl in enumerate(find_objects(labels), start=1):
        if sl is None:
            continue
        if sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == N or sl[1].stop == N:
            continue
        mask = labels[sl] == idx
        yy, xx = np.nonzero(mask)
        vals = mu[sl][mask]
        npix = vals.size
        a_pix = np.sqrt(npix / np.pi)
        rec = dict(pixels=npix, radius_sigma=a_pix / sigma_grid, r2_parabola=np.nan,
                   r2_gaussian=np.nan, aspect=np.nan, peak=float(vals.max()),
                   curvature=np.nan)
        if npix >= min_pixels:
            k = np.argmax(vals)
            x = (xx - xx[k]) / sigma_grid
            y = (yy - yy[k]) / sigma_grid
            A = np.vstack([np.ones_like(x), x, y, x * x, x * y, y * y]).T
            coef, *_ = np.linalg.lstsq(A, vals, rcond=None)
            rec["r2_parabola"] = _fit_r2(vals, A @ coef)
            curv = np.linalg.eigvalsh(np.array([[2 * coef[3], coef[4]], [coef[4], 2 * coef[5]]]))
            if curv.max() < 0:                      # a maximum: axis ratio of the ellipse
                rec["aspect"] = float(np.sqrt(curv.min() / curv.max()))
                rec["curvature"] = float(-curv.mean())  # mean |d^2 mu / dx^2|, x in sigma_e
            gcoef, *_ = np.linalg.lstsq(A, np.log(vals), rcond=None)
            rec["r2_gaussian"] = _fit_r2(vals, np.exp(A @ gcoef))
            # profile in the fitted ellipse's own coordinates: for an elliptic paraboloid
            # mu / mu_max = 1 - d^2 exactly, with d = 1 on the cap boundary
            H = np.array([[2 * coef[3], coef[4]], [coef[4], 2 * coef[5]]])
            if curv.max() < 0:
                g = coef[1:3]
                v0 = -np.linalg.solve(H, g)
                mu_max = coef[0] + 0.5 * g @ v0
                if mu_max > 0:
                    v = np.vstack([x - v0[0], y - v0[1]])
                    q = 0.5 * np.einsum("in,ij,jn->n", v, -H, v) / mu_max
                    d = np.sqrt(np.maximum(q, 0))
                    b = np.digitize(d, CAP_BINS) - 1
                    ok = (b >= 0) & (b < len(CAP_BINS) - 1)
                    sums = np.bincount(b[ok], weights=vals[ok] / mu_max,
                                       minlength=len(CAP_BINS) - 1)
                    cnts = np.bincount(b[ok], minlength=len(CAP_BINS) - 1)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        profiles.append(sums / cnts)
        out.append(rec)
    return out, profiles


def _summarize_caps(cap_list, profile_list, frames):
    if not cap_list:
        return dict(drive_caps_per_frame=0.0), np.full(len(CAP_BINS) - 1, np.nan)
    get = lambda k: np.array([c[k] for c in cap_list], float)
    r2p, r2g = get("r2_parabola"), get("r2_gaussian")
    resolved = np.isfinite(r2p)
    med = lambda v: float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
    summary = dict(
        drive_caps_per_frame=len(cap_list) / max(frames, 1),
        drive_resolved_fraction=float(resolved.mean()),
        drive_pixels_per_cap=float(np.median(get("pixels"))),
        drive_radius_sigma=float(np.median(get("radius_sigma"))),
        drive_r2_parabola=med(r2p), drive_r2_gaussian=med(r2g),
        drive_aspect=med(get("aspect")),
        drive_peak=med(get("peak")),
        drive_curvature=med(get("curvature")),
        drive_r2_parabola_p10=float(np.nanpercentile(r2p, 10)) if resolved.any() else np.nan,
    )
    prof = (np.nanmean(np.array(profile_list), axis=0) if profile_list
            else np.full(len(CAP_BINS) - 1, np.nan))
    return summary, prof


def _summarize_profiles(prof_list):
    """Median fit quality over all peaks and the mean profile."""
    if not prof_list:
        nan = np.array([np.nan])
        return nan, nan, np.nan, np.nan, np.nan, np.nan
    nb = min(len(c) for c, _ in prof_list)
    centers = prof_list[0][0][:nb]
    allp = np.concatenate([pr[:, :nb] for _, pr in prof_list])
    fits = [fit_bump(centers, row) for row in allp]
    med = lambda key: float(np.nanmedian([d[key] for d in fits])) if fits else np.nan
    return (centers, allp.mean(axis=0), med("r2_parabola"), med("r2_gaussian"),
            med("radius"), allp.shape[0] / len(prof_list))


class _Accumulator:
    def __init__(self, sim: Relu2D, point: ScalingPoint, B: int, n_frames: int, rng):
        N, dev = point.N, sim.device
        self.sim, self.p, self.B, self.N = sim, point, B, N
        self.sumF = torch.zeros((B, N, N), dtype=torch.complex128, device=dev)
        self.sumP = torch.zeros((B, N, N), dtype=torch.float64, device=dev)
        self.count = 0
        nsites = min(point.timeseries_sites, N * N)
        self.site_idx = torch.as_tensor(rng.choice(N * N, nsites, replace=False), device=dev)
        self.ts, self.mean_e, self.mean_i = [], [], []
        frame_bytes = 4 * N * N * B
        self.pr_stride = max(1, int(np.ceil(n_frames * frame_bytes / point.pr_max_bytes)))
        self.frames = []
        self.bal = torch.zeros((B, 7), dtype=torch.float64, device=dev)
        self.profile_every = max(1, n_frames // max(1, point.profile_frames))
        self.profiles = [[] for _ in range(B)]
        self.caps = [[] for _ in range(B)]
        self.cap_profiles = [[] for _ in range(B)]
        self.cap_frames = 0
        self.examples = None

    @torch.no_grad()
    def __call__(self, index, re, ri):
        F = torch.fft.fft2(re.double())
        self.sumF += F
        self.sumP += F.real**2 + F.imag**2
        self.count += 1
        self.mean_e.append(re.mean(dim=(1, 2)))
        self.mean_i.append(ri.mean(dim=(1, 2)))
        self.ts.append(re.reshape(self.B, -1)[:, self.site_idx])
        if index % self.pr_stride == 0:
            self.frames.append(re.reshape(self.B, -1).clone())
        # current balance on the E population (Figure 1 definition, model kernel)
        le, li = self.sim.local_fields(re, ri)
        J, u = self.sim.J, self.sim.u
        exc, inh = J[0, 0] * le, J[0, 1] * li
        net = u[0] + exc + inh
        canc = net.abs() / (abs(u[0]) + exc.abs() + inh.abs())
        act = (net > 0).to(canc.dtype)
        terms = [exc.mean(dim=(1, 2)), inh.mean(dim=(1, 2)), net.mean(dim=(1, 2)),
                 canc.mean(dim=(1, 2)), (canc * act).sum(dim=(1, 2)), act.sum(dim=(1, 2)),
                 (canc * (1 - act)).sum(dim=(1, 2))]
        self.bal += torch.stack([t.double() for t in terms], dim=1)
        if index % self.profile_every == 0:
            frames = re.float().cpu().numpy()
            mu = self.sim.inputs(re.double(), ri.double())[0].cpu().numpy()
            sg = self.p.sigma_e * self.N
            self.cap_frames += 1
            for b in range(self.B):
                c, prof = bump_profiles(frames[b], sg)
                if prof is not None:
                    self.profiles[b].append((c, prof))
                caps, profs = cap_fits(mu[b], sg)
                self.caps[b].extend(caps)
                self.cap_profiles[b].extend(profs)
        if self.examples is None:
            self.examples = (re[0].float().cpu().numpy(), ri[0].float().cpu().numpy())

    def finalize(self, sample_interval):
        p, N, T = self.p, self.N, self.count
        labels = _radial_labels(N)
        shells = N // 2 + 1
        freq = np.fft.fftfreq(N) * N
        wn_labels = np.floor(np.sqrt(freq[:, None] ** 2 + freq[None, :] ** 2) + 0.5).astype(int)
        wave_number = np.arange(1, wn_labels.max() + 1)
        ts = torch.stack(self.ts, dim=-1).float().cpu().numpy()           # (B, sites, T)
        mean_e = torch.stack(self.mean_e, dim=-1).cpu().numpy()
        mean_i = torch.stack(self.mean_i, dim=-1).cpu().numpy()
        max_lag = round(p.max_lag_seconds / sample_interval)
        out = []
        for b in range(self.B):
            P = (self.sumP[b] / T).cpu().numpy()
            meanF = (self.sumF[b] / T).cpu().numpy()
            var_k = np.maximum(P - np.abs(meanF) ** 2, 0.0)       # temporal variance per k
            Ps = P.copy()
            Ps[0, 0] = 0.0                                         # per-frame spatial centering
            corr = np.fft.ifft2(Ps).real
            corr = corr / corr[0, 0] if corr[0, 0] > 0 else corr * np.nan
            rad_corr = np.array([corr[labels == i].mean() for i in range(shells)])
            distance = np.arange(shells) / N
            power = np.array([Ps[wn_labels == i].sum() for i in wave_number])
            power = power / power.sum() if power.sum() > 0 else power * np.nan
            n_peak = wave_number[np.nanargmax(power)] if np.isfinite(power).any() else np.nan
            pr_fourier = var_k.sum() ** 2 / np.sum(var_k**2) if var_k.sum() > 0 else 0.0
            chi = np.sqrt(var_k[0, 0] / var_k.sum()) if var_k.sum() > 0 else np.nan
            # sample PR from stored frames (Figure 1 definition)
            X = torch.stack([f[b] for f in self.frames]).double()
            X = X - X.mean(dim=0, keepdim=True)
            G = X @ X.T
            pr_sample = float(torch.trace(G) ** 2 / (G**2).sum()) if torch.trace(G) > 0 else 0.0
            lag, acf = temporal_autocorrelation(ts[b], sample_interval, max_lag)
            window = min(p.spectrum_window_samples, ts.shape[-1])
            f, pf = temporal_spectrum(ts[b], sample_interval, window)
            bal = (self.bal[b] / T).cpu().numpy()
            n_act = bal[5]
            # bump shape: of r_E, and of the instantaneous drive relu(mu_E)
            centers, mean_profile, r2p, r2g, rad, n_peaks = _summarize_profiles(self.profiles[b])
            cap_summary, cap_profile = _summarize_caps(self.caps[b], self.cap_profiles[b],
                                                       self.cap_frames)
            scal = dict(
                N=N, sigma_e=p.sigma_e, K=p.K, grid_per_sigma=p.sigma_e * N,
                box_per_sigma=1 / p.sigma_e, frames=T, frames_pr=len(self.frames),
                rate_e=float(mean_e[b].mean()), rate_i=float(mean_i[b].mean()),
                temporal_std_e=float(np.sqrt(var_k.sum()) / N**2),
                chi=float(chi),
                chi_x_sqrt_area=float(chi / p.sigma_e) if np.isfinite(chi) else np.nan,
                pr_sample=pr_sample, pr_fourier=float(pr_fourier),
                pr_sample_per_site=pr_sample / N**2, pr_fourier_per_site=pr_fourier / N**2,
                pr_fourier_per_sigma2=pr_fourier * p.sigma_e**2,
                corr_length=_threshold(distance, rad_corr),
                corr_length_sigma=_threshold(distance, rad_corr) / p.sigma_e,
                corr_time=_threshold(lag, acf),
                peak_wave_number=float(n_peak),
                peak_k_sigma=float(2 * np.pi * n_peak * p.sigma_e),
                peak_frequency=float(f[np.nanargmax(pf)]) if np.isfinite(pf).any() else np.nan,
                exc_current=bal[0], inh_current=bal[1], net_current=bal[2],
                cancellation=bal[3],
                active_fraction=n_act / N**2,
                active_cancellation=bal[4] / n_act if n_act > 0 else np.nan,
                inactive_cancellation=bal[6] / (N**2 - n_act) if n_act < N**2 else np.nan,
                bump_r2_parabola=float(r2p), bump_r2_gaussian=float(r2g),
                bump_radius_sigma=float(rad), peaks_per_frame=float(n_peaks),
            )
            scal.update(cap_summary)
            curves = dict(
                distance=distance, spatial_correlation=rad_corr,
                wave_number=wave_number.astype(float), spatial_power=power,
                lag=lag, temporal_correlation=acf, frequency=f, temporal_power=pf,
                profile_d=centers, profile=mean_profile,
                cap_profile_d=0.5 * (CAP_BINS[1:] + CAP_BINS[:-1]), cap_profile=cap_profile,
                mean_e_trace=mean_e[b],
            )
            caps_b = self.caps[b][:20000]
            for key in ("radius_sigma", "r2_parabola", "peak", "curvature", "aspect", "pixels"):
                curves[f"cap_{key}"] = np.array([c[key] for c in caps_b], float)
            out.append((scal, curves))
        return out


def run_point(point: ScalingPoint, log=print):
    """Simulate all seeds of one condition and return per-seed (scalars, curves)."""
    dt, spf = point.resolved_dt()
    sim = Relu2D(point.N, point.K, point.J, point.tau, point.u, point.sigma, dt,
                 kernel=point.kernel, method=point.method, device=point.device)
    J = np.asarray(point.J, float)
    r0 = -np.linalg.inv(J) @ np.asarray(point.u, float)
    re0, ri0 = [], []
    for s in point.seeds:
        rng = np.random.RandomState(s)
        re0.append(r0[0] + 0.05 * rng.rand(point.N, point.N))
        ri0.append(r0[1] + 0.08 * rng.rand(point.N, point.N))
    re, ri = sim.to_state(np.stack(re0)), sim.to_state(np.stack(ri0))
    n_init = round(point.init_time / point.sample_interval) * spf
    n_frames = round(point.record_time / point.sample_interval)
    log(f"  N={point.N} sigma_e={point.sigma_e:.5g} K={point.K:g}: dt={dt:.3g} "
        f"({spf} steps/frame), {n_init + n_frames * spf} steps, device={sim.device}")
    re, ri = sim.run(re, ri, n_init)
    acc = _Accumulator(sim, point, len(point.seeds), n_frames,
                       np.random.default_rng(point.seeds[0]))
    re, ri = sim.run(re, ri, n_frames * spf, spf, acc)
    if not torch.isfinite(re).all():
        log("  WARNING: non-finite state")
    results = acc.finalize(point.sample_interval)
    for (scal, _), s in zip(results, point.seeds):
        scal.update(seed=s, dt=dt, method=point.method, kernel=point.kernel)
    return results, acc.examples
