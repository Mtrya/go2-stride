"""Evaluate one checkpoint on the reserved held-out terrain split (#172).

Uses only the repository's existing terrain generator and MuJoCo evaluator.
Scenes are generated with split="held-out" (seed 1619, 10 deg / 50 mm stairs /
60 mm obstacles / 480 mm spacing), which was deliberately excluded from all
training and tuning. Held-out dimensions are never overridden.

Usage:
    python tools/eval_held_out_terrain.py policy-0600.pt /tmp/held-out-eval \
        --videos flat ramp stairs obstacles
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from go2_stride.mujoco.eval import main as evaluate
from go2_stride.mujoco.terrain import STANDARD_KINDS, TERRAIN_SETS, generate_terrain

# Held-out parameters come only from TERRAIN_SETS["held-out"]. No overrides.
SCENES = {kind: (kind, {}) for kind in STANDARD_KINDS}


def verdict(metrics: dict) -> dict:
    clearance = (metrics.get("obstacle_clearance") or {}).get("first_all_feet_clear_s")
    passed = (
        bool(metrics.get("route_completed"))
        and not bool(metrics.get("fell"))
        and ("obstacle_clearance" not in metrics or clearance is not None)
    )
    return {
        "pass": passed,
        "route_completed": bool(metrics.get("route_completed")),
        "fell": bool(metrics.get("fell")),
        "first_all_feet_clear_s": clearance,
        "vx_rmse_m_s": metrics.get("vx_rmse_m_s"),
        "vy_rmse_m_s": metrics.get("vy_rmse_m_s"),
        "wz_rmse_rad_s": metrics.get("wz_rmse_rad_s"),
        "survival_time_s": metrics.get("survival_time_s"),
        "completed_steps": metrics.get("completed_steps"),
        "total_steps": metrics.get("total_steps"),
        "final_base_pos_m": metrics.get("final_base_pos_m"),
    }


def replay(checkpoint: Path, scene_dir: Path, output: Path, name: str, video: bool) -> dict:
    metrics_path = output / f"{name}.json"
    argv = [
        str(checkpoint),
        "--terrain-dir",
        str(scene_dir),
        "--protocol",
        "regular",
        "--track-obstacle-contact",
        "--metrics-out",
        str(metrics_path),
        "--trajectory-out",
        str(output / f"{name}.csv"),
        "--foot-trajectory-out",
        str(output / f"{name}-feet.csv"),
    ]
    if video:
        argv += ["--video-out", str(output / f"{name}.mp4")]
    if evaluate(argv) != 0:
        raise RuntimeError(f"MuJoCo evaluation failed for {name}")
    payload = json.loads(metrics_path.read_text())
    payload["scene_path"] = Path(payload["scene_path"]).name
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Policy checkpoint to evaluate")
    parser.add_argument("output", type=Path, help="New directory for scenes and results")
    parser.add_argument("--scenes", nargs="+", choices=sorted(SCENES), default=sorted(SCENES))
    parser.add_argument("--videos", nargs="*", default=[], metavar="SCENE")
    parser.add_argument("--scenes-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    unknown = set(args.videos) - set(SCENES)
    if unknown:
        parser.error(f"Unknown video scenes: {', '.join(sorted(unknown))}")
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    if args.scenes_dir is not None and not args.scenes_dir.is_dir():
        parser.error(f"Scenes directory does not exist: {args.scenes_dir}")
    args.output.mkdir(parents=True)

    params, seed = TERRAIN_SETS["held-out"]
    from dataclasses import asdict

    summary = {
        "checkpoint": str(args.checkpoint),
        "split": "held-out",
        "seed": seed,
        "parameters": asdict(params),
        "scenes": {},
    }
    for name in args.scenes:
        scene_dir = (
            args.scenes_dir / name if args.scenes_dir is not None else args.output / "scenes" / name
        )
        if args.scenes_dir is None:
            kind, _overrides = SCENES[name]
            generate_terrain(scene_dir, kind, "held-out")
        elif not (scene_dir / "scene.xml").is_file():
            parser.error(f"Missing scene in reuse directory: {scene_dir}")
        metrics = replay(args.checkpoint, scene_dir, args.output, name, name in args.videos)
        summary["scenes"][name] = verdict(metrics)
        print(
            f"{name}: pass={summary['scenes'][name]['pass']} "
            f"route={summary['scenes'][name]['route_completed']} "
            f"fell={summary['scenes'][name]['fell']}",
            flush=True,
        )
    summary["passed"] = sum(item["pass"] for item in summary["scenes"].values())
    summary["total"] = len(summary["scenes"])
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
