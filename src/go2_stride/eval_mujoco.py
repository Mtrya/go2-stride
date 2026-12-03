"""Evaluate a saved policy in headless MuJoCo on a fixed velocity sequence."""

from __future__ import annotations

import argparse
import csv
import json
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from math import isclose, isfinite
from pathlib import Path

import numpy as np
import torch

from go2_stride.interface import (
    ACTION_SIZE,
    COMMAND_LIMITS,
    OBSERVATION_SIZE,
    ControlConfig,
    joint_targets_numpy,
    observation_numpy,
    world_to_base_numpy,
)
from go2_stride.mujoco_sim import Go2MuJoCoSim, ObstacleContact, StepTelemetry
from go2_stride.mujoco_video import FollowVideo
from go2_stride.policy import ActorCritic, load_policy


@dataclass(frozen=True)
class CommandSegment:
    """Piecewise-constant body-frame velocity command segment."""

    duration_s: float
    vx_m_s: float
    vy_m_s: float
    wz_rad_s: float

    def __post_init__(self) -> None:
        if not isfinite(self.duration_s) or self.duration_s <= 0:
            raise ValueError("Command duration must be finite and positive")
        for axis, value, limit in zip(
            ("vx_m_s", "vy_m_s", "wz_rad_s"),
            (self.vx_m_s, self.vy_m_s, self.wz_rad_s),
            COMMAND_LIMITS,
            strict=True,
        ):
            if not isfinite(value) or abs(value) > limit:
                raise ValueError(f"{axis} must be within ±{limit}, got {value}")


DEFAULT_EVAL_SCHEDULE: tuple[CommandSegment, ...] = (
    CommandSegment(duration_s=1.0, vx_m_s=0.0, vy_m_s=0.0, wz_rad_s=0.0),
    CommandSegment(duration_s=2.0, vx_m_s=0.6, vy_m_s=0.0, wz_rad_s=0.0),
    CommandSegment(duration_s=2.0, vx_m_s=1.0, vy_m_s=0.0, wz_rad_s=0.0),
    CommandSegment(duration_s=2.0, vx_m_s=0.5, vy_m_s=0.25, wz_rad_s=0.4),
    CommandSegment(duration_s=2.0, vx_m_s=0.4, vy_m_s=-0.25, wz_rad_s=-0.4),
    CommandSegment(duration_s=1.0, vx_m_s=0.0, vy_m_s=0.0, wz_rad_s=0.0),
)


@dataclass(frozen=True)
class TrajectorySample:
    """Per-control-step evaluation record."""

    sim_time_s: float
    cmd_vx_m_s: float
    cmd_vy_m_s: float
    cmd_wz_rad_s: float
    meas_vx_m_s: float
    meas_vy_m_s: float
    meas_wz_rad_s: float
    base_x_m: float
    base_y_m: float
    base_z_m: float
    proj_gravity_z: float


@dataclass(frozen=True)
class FootSample:
    sim_time_s: float
    foot: str
    center_x_m: float
    center_y_m: float
    center_z_m: float
    contact: bool


@dataclass(frozen=True)
class EvalSummary:
    """Aggregate metrics over a MuJoCo evaluation episode."""

    scene_path: str
    total_steps: int
    completed_steps: int
    survival_time_s: float
    fell: bool
    finite: bool
    vx_rmse_m_s: float | None
    vy_rmse_m_s: float | None
    wz_rmse_rad_s: float | None
    distance_xy_m: float
    min_base_z_m: float
    final_base_pos_m: tuple[float, float, float]


def _step_count(duration_s: float, step_s: float) -> int:
    ratio = duration_s / step_s
    count = round(ratio)
    if count < 1 or not isclose(ratio, count, rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"{duration_s:g} s must be a positive multiple of {step_s:g} s")
    return count


@torch.inference_mode()
def evaluate_policy_in_mujoco(
    policy: ActorCritic,
    control: ControlConfig,
    schedule: tuple[CommandSegment, ...] = DEFAULT_EVAL_SCHEDULE,
    scene_path: str | Path | None = None,
    stop_on_fall: bool = True,
    foot_samples: list[FootSample] | None = None,
    video_out: Path | None = None,
    *,
    obstacle_contacts: list[ObstacleContact] | None = None,
) -> tuple[EvalSummary, list[TrajectorySample]]:
    """Run deterministic policy rollout in headless MuJoCo over ``schedule``."""
    if policy.config.actor_obs_size != OBSERVATION_SIZE or policy.config.action_size != ACTION_SIZE:
        raise ValueError("Checkpoint actor dimensions must match the Go2 observation and action")
    if not schedule:
        raise ValueError("The evaluation schedule is empty")
    sim = Go2MuJoCoSim(scene_path=scene_path, track_obstacle_contact=obstacle_contacts is not None)
    substeps = _step_count(control.period_s, sim.dt_s)
    segment_steps = [_step_count(segment.duration_s, control.period_s) for segment in schedule]
    commands = np.repeat(
        [(segment.vx_m_s, segment.vy_m_s, segment.wz_rad_s) for segment in schedule],
        segment_steps,
        axis=0,
    )

    nominal_targets = dict(zip(control.joint_names, control.nominal_joint_pos_rad, strict=True))
    telemetry = sim.reset_to_standing(nominal_targets)
    recording = FollowVideo(video_out, sim.model, control.period_s) if video_out else nullcontext()
    with recording as video:
        result = _rollout(
            sim,
            telemetry,
            policy,
            control,
            substeps,
            commands,
            stop_on_fall,
            foot_samples,
            video,
        )
    if obstacle_contacts is not None and sim.first_obstacle_contact is not None:
        obstacle_contacts.append(sim.first_obstacle_contact)
    return result


def _rollout(
    sim: Go2MuJoCoSim,
    telemetry: StepTelemetry,
    policy: ActorCritic,
    control: ControlConfig,
    substeps: int,
    commands: np.ndarray,
    stop_on_fall: bool,
    foot_samples: list[FootSample] | None,
    video: FollowVideo | None,
) -> tuple[EvalSummary, list[TrajectorySample]]:
    foot_geoms = {}
    if foot_samples is not None:
        foot_geoms = {name: sim.model.geom(name).id for name in ("FL", "FR", "RL", "RR")}
    action = np.zeros(ACTION_SIZE, dtype=np.float32)
    parameter = next(policy.parameters())
    samples: list[TrajectorySample] = []
    first_fall_s = None
    finite = telemetry.is_finite
    final_pos = telemetry.base_pos_m
    distance_xy_m = 0.0
    min_base_z_m = float(final_pos[2])

    for step_idx, cmd in enumerate(commands):
        if not finite:
            break
        dof_pos = np.array(
            [telemetry.joint_pos_rad[name] for name in control.joint_names],
        )
        dof_vel = np.array(
            [telemetry.joint_vel_rad_s[name] for name in control.joint_names],
        )
        obs = observation_numpy(
            cmd,
            telemetry.base_quat_wxyz,
            telemetry.base_angular_vel_rad_s,
            dof_pos,
            dof_vel,
            action,
            control,
        )
        action = policy(torch.as_tensor(obs, dtype=parameter.dtype, device=parameter.device))
        action = action.cpu().numpy()
        if not np.isfinite(action).all():
            finite = False
            break
        telemetry = sim.step_joint_targets(
            dict(zip(control.joint_names, joint_targets_numpy(action, control), strict=True)),
            n_substeps=substeps,
            kp_nm_per_rad=control.kp_nm_per_rad,
            kd_nms_per_rad=control.kd_nms_per_rad,
        )
        # MuJoCo can reset unstable dynamics automatically. Detect a reset via the clock.
        finite = telemetry.is_finite and isclose(
            telemetry.sim_time_s,
            (step_idx + 1) * control.period_s,
            rel_tol=0,
            abs_tol=1e-7,
        )
        if not finite:
            break

        post_quat = telemetry.base_quat_wxyz
        post_lin_vel_body = world_to_base_numpy(post_quat, telemetry.base_linear_vel_world_m_s)
        proj_grav = world_to_base_numpy(post_quat, np.array((0.0, 0.0, -1.0)))

        distance_xy_m += float(np.linalg.norm(telemetry.base_pos_m[:2] - final_pos[:2]))
        final_pos = telemetry.base_pos_m
        base_z = float(final_pos[2])
        min_base_z_m = min(min_base_z_m, base_z)

        samples.append(
            TrajectorySample(
                sim_time_s=telemetry.sim_time_s,
                cmd_vx_m_s=float(cmd[0]),
                cmd_vy_m_s=float(cmd[1]),
                cmd_wz_rad_s=float(cmd[2]),
                meas_vx_m_s=float(post_lin_vel_body[0]),
                meas_vy_m_s=float(post_lin_vel_body[1]),
                meas_wz_rad_s=float(telemetry.base_angular_vel_rad_s[2]),
                base_x_m=float(final_pos[0]),
                base_y_m=float(final_pos[1]),
                base_z_m=base_z,
                proj_gravity_z=float(proj_grav[2]),
            )
        )

        if video is not None:
            video.write(sim.data, final_pos)
        torso_contact = False
        if first_fall_s is None or foot_samples is not None:
            torso_contact = sim.base_has_external_contact()
        if foot_samples is not None:
            foot_samples.extend(_foot_samples(sim, foot_geoms, telemetry.sim_time_s))
        if first_fall_s is None and (proj_grav[2] > -0.5 or torso_contact):
            first_fall_s = telemetry.sim_time_s
            if stop_on_fall:
                break

    if samples:
        vx_err = np.array([s.meas_vx_m_s - s.cmd_vx_m_s for s in samples], dtype=np.float64)
        vy_err = np.array([s.meas_vy_m_s - s.cmd_vy_m_s for s in samples], dtype=np.float64)
        wz_err = np.array([s.meas_wz_rad_s - s.cmd_wz_rad_s for s in samples], dtype=np.float64)
        vx_rmse = float(np.sqrt(np.mean(vx_err**2)))
        vy_rmse = float(np.sqrt(np.mean(vy_err**2)))
        wz_rmse = float(np.sqrt(np.mean(wz_err**2)))
    else:
        vx_rmse = vy_rmse = wz_rmse = None

    survival_time_s = first_fall_s if first_fall_s is not None else len(samples) * control.period_s

    summary = EvalSummary(
        scene_path=str(sim.scene_path),
        total_steps=len(commands),
        completed_steps=len(samples),
        survival_time_s=survival_time_s,
        fell=first_fall_s is not None,
        finite=finite,
        vx_rmse_m_s=vx_rmse,
        vy_rmse_m_s=vy_rmse,
        wz_rmse_rad_s=wz_rmse,
        distance_xy_m=distance_xy_m,
        min_base_z_m=min_base_z_m,
        final_base_pos_m=tuple(float(x) for x in final_pos),
    )
    return summary, samples


def _foot_samples(
    sim: Go2MuJoCoSim,
    foot_geoms: dict[str, int],
    sim_time_s: float,
) -> list[FootSample]:
    """Read foot sphere centers and contacts after the simulator refreshes collisions."""
    touching = set()
    geom_roots = sim.model.body_rootid[sim.model.geom_bodyid]
    for contact in sim.data.contact:
        first, second = contact.geom
        if contact.dist <= 0 and min(first, second) >= 0:
            if geom_roots[first] != geom_roots[second]:
                touching.update((first, second))
    return [
        FootSample(sim_time_s, name, *map(float, sim.data.geom_xpos[geom_id]), geom_id in touching)
        for name, geom_id in foot_geoms.items()
    ]


def evaluate_checkpoint_in_mujoco(
    checkpoint_path: str | Path,
    schedule: tuple[CommandSegment, ...] = DEFAULT_EVAL_SCHEDULE,
    scene_path: str | Path | None = None,
    stop_on_fall: bool = True,
    foot_samples: list[FootSample] | None = None,
    video_out: Path | None = None,
    *,
    obstacle_contacts: list[ObstacleContact] | None = None,
) -> tuple[EvalSummary, list[TrajectorySample]]:
    """Load a checkpoint from disk and evaluate it in headless MuJoCo."""
    policy, control = load_policy(checkpoint_path)
    return evaluate_policy_in_mujoco(
        policy=policy,
        control=control,
        schedule=schedule,
        scene_path=scene_path,
        stop_on_fall=stop_on_fall,
        foot_samples=foot_samples,
        video_out=video_out,
        obstacle_contacts=obstacle_contacts,
    )


def save_trajectory_csv(path: str | Path, samples: list[TrajectorySample]) -> Path:
    return _save_csv(path, samples, TrajectorySample)


def _save_csv(path: str | Path, samples, sample_type) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(sample_type.__dataclass_fields__)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            writer.writerow(asdict(sample))
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate a Go2 Stride policy checkpoint in headless MuJoCo."
    )
    parser.add_argument("checkpoint", type=Path, help="Path to a saved .pt policy checkpoint.")
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument("--scene", type=Path, help="Optional custom MuJoCo scene.")
    scene.add_argument(
        "--terrain-dir", type=Path, help="Directory generated by go2-mujoco-terrain."
    )
    parser.add_argument("--protocol", choices=("regular", "extreme"), default="regular")
    parser.add_argument("--schedule", type=Path, help="JSON list of velocity command segments.")
    parser.add_argument(
        "--metrics-out", type=Path, default=None, help="Optional path to write JSON metrics."
    )
    parser.add_argument(
        "--trajectory-out", type=Path, default=None, help="Optional path to write CSV trajectory."
    )
    parser.add_argument(
        "--foot-trajectory-out", type=Path, help="CSV of foot centers and contacts."
    )
    parser.add_argument(
        "--track-obstacle-contact",
        action="store_true",
        help="Report the first contact with a named piece of generated terrain.",
    )
    parser.add_argument("--video-out", type=Path, help="Optional path to write an MP4 follow view.")
    parser.add_argument(
        "--no-stop-on-fall",
        action="store_true",
        help="Continue running the full schedule even after a fall is detected.",
    )
    args = parser.parse_args(argv)

    schedule = DEFAULT_EVAL_SCHEDULE
    scenario = None
    scene_path = args.scene
    schedule_path = args.schedule
    if args.terrain_dir is not None:
        scene_path = args.terrain_dir / "scene.xml"
        scenario = json.loads((args.terrain_dir / "terrain.json").read_text())
        scenario["protocol"] = args.protocol if schedule_path is None else "custom"
        schedule_path = schedule_path or args.terrain_dir / f"{args.protocol}.json"
    elif args.protocol == "extreme":
        parser.error("--protocol extreme requires --terrain-dir")
    if schedule_path is not None:
        try:
            schedule = tuple(
                CommandSegment(**segment) for segment in json.loads(schedule_path.read_text())
            )
        except (OSError, TypeError, ValueError) as error:
            parser.error(f"Invalid command schedule: {error}")

    feet = [] if args.foot_trajectory_out else None
    obstacles = [] if args.track_obstacle_contact else None
    summary, samples = evaluate_checkpoint_in_mujoco(
        checkpoint_path=args.checkpoint,
        schedule=schedule,
        scene_path=scene_path,
        stop_on_fall=not args.no_stop_on_fall,
        foot_samples=feet,
        video_out=args.video_out,
        obstacle_contacts=obstacles,
    )
    result = asdict(summary)
    if obstacles is not None:
        result["first_obstacle_contact"] = asdict(obstacles[0]) if obstacles else None
    if scenario is not None:
        result["scenario"] = scenario
        result["route_completed"] = False
        for sample in samples:
            if abs(sample.base_y_m) > scenario["route_half_width_m"]:
                break
            if sample.base_x_m >= scenario["route_goal_x_m"]:
                result["route_completed"] = True
                break
    metrics = json.dumps(result, indent=2, allow_nan=False)
    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(metrics + "\n")
    if args.trajectory_out is not None:
        save_trajectory_csv(args.trajectory_out, samples)

    if args.foot_trajectory_out is not None:
        _save_csv(args.foot_trajectory_out, feet, FootSample)

    print(metrics)
    return 0 if summary.finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
