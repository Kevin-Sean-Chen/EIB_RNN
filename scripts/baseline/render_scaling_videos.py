"""Render MP4 movies of r_E for a list of conditions (configs/baseline/scaling_videos.yaml).

Each movie entry may set: name, N, sigma_e, K, kernel, method, dt, cfl, init_time,
duration, frame_interval, seed, max_pixels, quantity. Unset fields come from `defaults`.

gamma (display only, default 1): colour = (value / vmax) ** gamma.
quantity: 'drive' (default) = relu(mu_E), the instantaneous E drive with
mu_E = sqrt(K)(u_E + J_EE g_E*r_E + J_EI g_I*r_I); 'rate' = r_E.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root))

from src.analysis.scaling import ScalingPoint
from src.config import load_yaml
from src.fast_relu2d import Relu2D
import torch


def colorize(frames: np.ndarray, vmin: float, vmax: float, cmap="magma") -> np.ndarray:
    import matplotlib

    lut = (matplotlib.colormaps[cmap](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    idx = np.clip((frames - vmin) / (vmax - vmin + 1e-12) * 255, 0, 255).astype(np.uint8)
    return lut[idx]


def render(movie: dict, out_dir: Path):
    import imageio.v2 as imageio

    p = ScalingPoint(N=movie["N"], sigma_e=movie["sigma_e"], K=movie["K"],
                     kernel=movie.get("kernel", "periodic"), method=movie.get("method", "rk4"),
                     dt=movie.get("dt"), cfl=movie.get("cfl", 0.5),
                     sample_interval=movie.get("frame_interval", 1e-3), tau=tuple(movie.get("tau", (0.01, 0.02))))
    dt, spf = p.resolved_dt()
    sim = Relu2D(p.N, p.K, p.J, p.tau, p.u, p.sigma, dt, kernel=p.kernel, method=p.method,
                 device=movie.get("device"))
    rng = np.random.RandomState(movie.get("seed", 7))
    r0 = -np.linalg.inv(np.asarray(p.J, float)) @ np.asarray(p.u, float)
    re = sim.to_state(r0[0] + 0.05 * rng.rand(p.N, p.N))
    ri = sim.to_state(r0[1] + 0.08 * rng.rand(p.N, p.N))
    re, ri = sim.run(re, ri, round(movie.get("init_time", 0.3) / p.sample_interval) * spf)
    n_frames = round(movie.get("duration", 0.3) / p.sample_interval)
    stride = max(1, int(np.ceil(p.N / movie.get("max_pixels", 1024))))
    frames = []
    quantity = movie.get("quantity", "drive")

    def grab(i, a, b):
        x = torch.relu(sim.inputs(a, b)[0]) if quantity == "drive" else a
        frames.append(x[0, ::stride, ::stride].float().cpu().numpy())

    sim.run(re, ri, n_frames * spf, spf, grab)
    frames = np.stack(frames).astype(np.float32)
    if not np.isfinite(frames).all():
        print(f"  WARNING: non-finite values in {movie['name']}")
        frames = np.nan_to_num(frames, nan=0.0, posinf=0.0)
    positive = frames[frames > 0]
    vmax = float(np.percentile(positive, movie.get("vmax_percentile", 99.5))) if positive.size else 1.0
    vmin = 0.0
    gamma = movie.get("gamma", 1.0)          # <1 brightens small values (display only)
    shown = np.clip(frames / vmax, 0, 1) ** gamma
    rgb = colorize(shown, 0.0, 1.0)
    scale = max(1, 512 // rgb.shape[1])                      # upsample small grids
    rgb = rgb.repeat(scale, axis=1).repeat(scale, axis=2)
    pad = (-rgb.shape[1]) % 16                                # codec-friendly size
    if pad:
        rgb = np.pad(rgb, ((0, 0), (0, pad), (0, pad), (0, 0)))
    path = out_dir / f"{movie['name']}.mp4"
    fps = movie.get("fps", 30)
    imageio.mimwrite(path, rgb, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    imageio.imwrite(out_dir / f"{movie['name']}_frame.png", rgb[len(rgb) // 2])
    info = dict(movie, dt=dt, steps_per_frame=spf, vmax=vmax, frames=len(frames),
                seconds_per_video_second=p.sample_interval * fps,
                quantity=quantity, active_fraction=float((frames > 0).mean()), gamma=gamma,
                mean_value=float(frames.mean()))
    print(f"  wrote {path} ({len(frames)} frames, dt={dt:.3g}, vmax={vmax:.2f})", flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline/scaling_videos.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    doc = load_yaml(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    infos = {}
    info_path = args.out / "videos.json"
    if info_path.exists():
        infos = json.loads(info_path.read_text())
    for movie in doc["movies"]:
        movie = {**doc.get("defaults", {}), **movie}
        if args.only and movie["name"] not in args.only:
            continue
        print(f"Rendering {movie['name']}", flush=True)
        infos[movie["name"]] = render(movie, args.out)
        info_path.write_text(json.dumps(infos, indent=2))


if __name__ == "__main__":
    main()
