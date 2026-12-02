import unittest

import numpy as np
import torch

from src.analysis import spontaneous as sp
from src.analysis.scaling import ScalingPoint, _Accumulator, bump_profiles, cap_fits, fit_bump
from src.fast_relu2d import Relu2D, gaussian_weights_1d
from src.local import LocalConfig, simulate_local, initial_rates


class FastSimulatorTest(unittest.TestCase):
    def test_legacy_euler_matches_simulate_local(self):
        config = LocalConfig(N=15, K=100.0, seed=3, init_steps=0, record_steps=20,
                             steps_per_record=1, tau_i=0.02)
        reference = simulate_local(config)
        re0, ri0 = initial_rates(config, np.random.RandomState(config.seed))
        sim = Relu2D(config.N, config.K, config.coupling, (config.tau_e, config.tau_i),
                     config.drive, config.sigma, config.dt, kernel="legacy",
                     method="euler", device="cpu", dtype=torch.float64)
        frames = []
        sim.run(re0, ri0, 20, 1, lambda i, re, ri: frames.append(re[0].numpy()))
        fast = np.stack(frames, axis=-1)
        np.testing.assert_allclose(fast, reference.excitatory, rtol=1e-4, atol=1e-4)

    def test_periodic_kernel_is_normalized(self):
        for N, sigma in [(15, 0.05), (45, 0.2), (81, 0.01)]:
            self.assertAlmostEqual(gaussian_weights_1d(N, sigma).sum(), 1.0)
        self.assertAlmostEqual(gaussian_weights_1d(31, 0.05, "legacy").sum(), 3.0, places=6)

    def test_rk4_converges(self):
        args = (15, 100.0, ((1, -4), (2, -2)), (0.01, 0.02), (10, 0), (0.05, 0.07))
        rng = np.random.RandomState(0)
        re0, ri0 = 3 + 0.1 * rng.rand(15, 15), 2 + 0.1 * rng.rand(15, 15)
        def final(dt, method):
            sim = Relu2D(*args, dt, method=method, device="cpu", dtype=torch.float64)
            return sim.run(re0, ri0, round(0.01 / dt))[0].numpy()

        reference = final(2.5e-6, "rk4")
        rk4_error = np.abs(final(1e-4, "rk4") - reference).max()
        euler_error = np.abs(final(1e-4, "euler") - reference).max()
        self.assertLess(rk4_error, 2e-3)
        self.assertLess(rk4_error, euler_error / 50)


class StreamingMetricsTest(unittest.TestCase):
    def test_matches_figure1_definitions(self):
        point = ScalingPoint(N=15, sigma_e=0.1, K=1e4, seeds=(1,), timeseries_sites=10**6,
                             profile_frames=5, spectrum_window_samples=40)
        dt, spf = 2e-5, 5
        sim = Relu2D(point.N, point.K, point.J, point.tau, point.u, point.sigma, dt,
                     device="cpu", dtype=torch.float64)
        rng = np.random.RandomState(1)
        re = sim.to_state(3 + rng.rand(15, 15))
        ri = sim.to_state(2 + rng.rand(15, 15))
        re, ri = sim.run(re, ri, 2000)
        n_frames = 120
        acc = _Accumulator(sim, point, 1, n_frames, np.random.default_rng(0))
        frames = []

        def both(i, a, b):
            acc(i, a, b)
            frames.append(a[0].numpy().copy())

        sim.run(re, ri, n_frames * spf, spf, both)
        scal, curves = acc.finalize(dt * spf)[0]
        activity = np.stack(frames, axis=-1)
        self.assertGreater(activity.std(axis=-1).mean(), 1e-3)  # not a fixed point
        _, corr = sp.radial_spatial_correlation(activity)
        np.testing.assert_allclose(curves["spatial_correlation"], corr, atol=1e-8)
        _, power = sp.radial_spatial_spectrum(activity)
        np.testing.assert_allclose(curves["spatial_power"], power, atol=1e-8)
        self.assertAlmostEqual(scal["pr_sample"], sp.participation_dimension(activity), places=6)
        # temporal ACF: site order differs, average must not
        _, acf = sp.temporal_autocorrelation(activity, dt * spf, round(0.25 / (dt * spf)))
        np.testing.assert_allclose(curves["temporal_correlation"], acf, atol=1e-5)
        # Fourier PR >= sample PR (diagonal of covariance in Fourier basis)
        self.assertGreaterEqual(scal["pr_fourier"] + 1e-9, scal["pr_sample"])


class BumpShapeTest(unittest.TestCase):
    def test_parabolic_bumps_are_recognized(self):
        N, sg = 101, 4.0
        y, x = np.mgrid[:N, :N]
        frame = np.zeros((N, N))
        for cy, cx in [(20, 20), (20, 70), (70, 45)]:
            d2 = ((y - cy) ** 2 + (x - cx) ** 2) / sg**2
            frame = np.maximum(frame, np.maximum(1 - d2 / 4.0, 0))  # radius 2 sigma
        c, prof = bump_profiles(frame, sg)
        fits = [fit_bump(c, p) for p in prof]
        self.assertEqual(len(fits), 3)
        for f in fits:
            self.assertGreater(f["r2_parabola"], 0.99)
            self.assertAlmostEqual(f["radius"], 2.0, delta=0.15)
            self.assertLess(f["r2_gaussian"], f["r2_parabola"])


class CapFitTest(unittest.TestCase):
    def test_paraboloid_caps_vs_gaussian_caps(self):
        N, sg = 201, 20.0
        y, x = np.mgrid[:N, :N].astype(float)
        smooth = -1.0 + 0 * x
        for cy, cx, h in [(50, 50, 1.0), (60, 140, 2.0), (150, 100, 1.5)]:
            d2 = ((y - cy) ** 2 + 0.5 * (x - cx) ** 2) / sg**2
            smooth = np.maximum(smooth, h - 4.0 * d2)       # elliptic paraboloid caps
        caps, profs = cap_fits(smooth, sg)
        self.assertEqual(len(caps), 3)
        for c in caps:
            self.assertGreater(c["r2_parabola"], 0.999)
            self.assertLess(c["r2_gaussian"], c["r2_parabola"])
        # A smooth (Gaussian) input cut deep below its maximum is not a paraboloid;
        # cut close to its maximum (small cap) it becomes one.
        bump = np.exp(-((y - 100) ** 2 + (x - 100) ** 2) / (2 * sg**2))
        deep, _ = cap_fits(bump - 0.2, sg)
        shallow, _ = cap_fits(bump - 0.95, sg)
        self.assertLess(deep[0]["r2_parabola"], 0.99)
        self.assertGreater(shallow[0]["r2_parabola"], 0.999)
        self.assertLess(shallow[0]["radius_sigma"], deep[0]["radius_sigma"])


if __name__ == "__main__":
    unittest.main()
