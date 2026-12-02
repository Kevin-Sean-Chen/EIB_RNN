"""Scan spontaneous-activity metrics in the high-resolution and many-bump limits.

Two families of conditions, each for every K in scan.K_values:

  resolution : fixed sigma_e, increasing N           (grid points per sigma grows)
  many_bumps : fixed grid points per sigma, N grows   (sigma_e = grid_per_sigma / N,
               so the box holds ~ (1/sigma_e)^2 bumps)

Results are appended to metrics.csv after every condition, so an interrupted run
can be resumed with --resume <run directory>.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root))

from src.analysis.scaling import ScalingPoint, run_point
from src.config import load_yaml, save_yaml
from src.io import create_run_directory, runtime_metadata, save_csv, save_json, save_npz


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path("configs/baseline/resolution_scaling.yaml"))
    parser.add_argument("--output-root", type=Path, help="override run.output_root")
    parser.add_argument("--resume", type=Path, help="existing run directory to continue")
    parser.add_argument("--only", choices=["resolution", "many_bumps"])
    parser.add_argument("--max-N", type=int, help="skip conditions with larger N")
    parser.add_argument("--min-N", type=int, help="skip conditions with smaller N")
    parser.add_argument("--plot-only", action="store_true")
    return parser.parse_args()


def build_points(doc: dict) -> list[tuple[str, ScalingPoint]]:
    model, sim, ana, scan = (doc.get(k, {}) for k in ("model", "simulation", "analysis", "scan"))
    common = {**model, **sim, **ana}
    for key in ("J", "u", "tau", "seeds"):
        if key in common:
            common[key] = tuple(tuple(v) if isinstance(v, list) else v for v in common[key])
    points = []
    for K in scan["K_values"]:
        res = scan.get("resolution")
        if res:
            for N in res["N_values"]:
                points.append(("resolution", ScalingPoint(N=N, sigma_e=res["sigma_e"], K=K, **common)))
        mb = scan.get("many_bumps")
        if mb:
            for N in mb["N_values"]:
                points.append(("many_bumps",
                               ScalingPoint(N=N, sigma_e=mb["grid_per_sigma"] / N, K=K, **common)))
    return sorted(points, key=lambda fp: (fp[1].N, fp[1].K))


def tag(family, p):
    return f"{family}_K{p.K:g}_N{p.N}"


def main():
    args = parse_args()
    if args.resume:
        run_dir = args.resume
        doc = load_yaml(run_dir / "config.yaml")
    else:
        doc = load_yaml(args.config)
        run = doc.get("run", {})
        root = args.output_root or Path(run.get("output_root", "output/scans"))
        if not root.is_absolute():
            root = repo_root / root
        run_dir = create_run_directory(root, run.get("experiment", "resolution_scaling"),
                                       run.get("run_id"))
        save_yaml(run_dir / "config.yaml", doc)
        save_json(run_dir / "metadata.json", runtime_metadata(repo_root))
    print(f"Run directory: {run_dir}", flush=True)
    if not args.plot_only:
        (run_dir / "curves").mkdir(exist_ok=True)
        csv_path = run_dir / "metrics.csv"
        rows = load_rows(csv_path)
        done = {r["tag"] for r in rows}
        for family, point in build_points(doc):
            if args.only and family != args.only:
                continue
            if args.max_N and point.N > args.max_N:
                continue
            if args.min_N and point.N < args.min_N:
                continue
            t = tag(family, point)
            if t in done:
                continue
            print(f"[{family}]", flush=True)
            results, (ex_e, ex_i) = run_point(point, log=lambda s: print(s, flush=True))
            for scal, curves in results:
                scal.update(tag=t, family=family)
                rows.append(scal)
                save_npz(run_dir / "curves" / f"{t}_seed{scal['seed']}.npz",
                         {k: np.asarray(v) for k, v in curves.items()})
            save_npz(run_dir / "curves" / f"{t}_example.npz", {"excitatory": ex_e, "inhibitory": ex_i})
            save_csv(csv_path, list(rows[0].keys()), rows)
            s = results[0][0]
            print(f"  rate_e={s['rate_e']:.3f} active={s['active_fraction']:.2f} "
                  f"corr_len/sigma={s['corr_length_sigma']:.2f} k*sigma={s['peak_k_sigma']:.2f} "
                  f"PR/site={s['pr_fourier_per_site']:.4f} chi={s['chi']:.3f} "
                  f"| relu(mu) bumps: {s.get('drive_caps_per_frame', float('nan')):.1f}/frame "
                  f"radius/sigma={s.get('drive_radius_sigma', float('nan')):.3f} "
                  f"px={s.get('drive_pixels_per_cap', float('nan')):.0f} "
                  f"R2 quad={s.get('drive_r2_parabola', float('nan')):.4f} "
                  f"aspect={s.get('drive_aspect', float('nan')):.2f}",
                  flush=True)
    from scripts.baseline.plot_resolution_scaling import plot_run
    plot_run(run_dir)


def load_rows(path):
    if not path.exists():
        return []
    import csv
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


if __name__ == "__main__":
    main()
