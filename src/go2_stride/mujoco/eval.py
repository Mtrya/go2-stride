"""Evaluate a saved policy in headless MuJoCo on a fixed velocity sequence."""

from __future__ import annotations

import argparse
import csv
import json
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

import mujoco
import numpy as np

from go2_stride.interface import COMMAND_MIN, ControlConfig
from go2_stride.mujoco.control import MuJoCoPolicy, body_velocity, gravity_z, step_count
from go2_stride.mujoco.height_sensor import MuJoCoHeightSensor
from go2_stride.mujoco.obstacle_contacts import TopContact, TopContactVelocity, sample_top_contacts
from go2_stride.mujoco.policy import ActionBlendPolicy, load_mujoco_policy
from go2_stride.mujoco.sim import Go2MuJoCoSim, ObstacleContact, StepTelemetry
from go2_stride.mujoco.video import FollowVideo
from go2_stride.rl.policy import ActorCritic
from go2_stride.robot import GO2_JOINT_NAMES


@dataclass(frozen=True)
class CommandSegment:
    """Piecewise-constant body-frame velocity command segment."""

    duration_s: float
    vx_m_s: float
    vy_m_s: float
    wz_rad_s: float
    target_base_height_m: float | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.duration_s) or self.duration_s <= 0:
            raise ValueError("Command duration must be finite and positive")
        for axis, value, lower in zip(
            ("vx_m_s", "vy_m_s", "wz_rad_s"),
            (self.vx_m_s, self.vy_m_s, self.wz_rad_s),
            COMMAND_MIN,
            strict=True,
        ):
            if not isfinite(value) or value < lower or (axis != "vx_m_s" and value > -lower):
                raise ValueError(f"Invalid {axis} command: {value}")
        height = self.target_base_height_m
        if height is not None and (not isfinite(height) or height <= 0):
            raise ValueError("Target base height must be finite and positive")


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
    cmd_base_height_m: float | None = None
    meas_base_height_m: float | None = None


@dataclass(frozen=True)
class FootSample:
    sim_time_s: float
    foot: str
    center_x_m: float
    center_y_m: float
    center_z_m: float
    contact: bool
    clearance_m: float | None = None


@dataclass(frozen=True)
class MotionSample:
    """Body and joint diagnostics sampled with the foot contacts."""

    sim_time_s: float
    joint_speed_rms_rad_s: float
    roll_rate_rad_s: float
    pitch_rate_rad_s: float
    nonfoot_terrain_contact: bool
    joints_at_limit: int
    actuator_torque_nm: tuple[float, ...]
    pitch_rad: float = 0.0
    base_quat_wxyz: tuple[float, ...] = ()
    hip_abduction_rad: tuple[float, ...] = ()


@dataclass(frozen=True)
class ObstacleClearance:
    last_obstacle_far_x_m: float
    first_all_feet_clear_s: float | None


@dataclass(frozen=True)
class PlanarPush:
    start_s: float
    duration_s: float
    force_n: float
    world_axis: str = "y"

    def forces(self, period_s: float, total_steps: int) -> np.ndarray:
        if self.world_axis not in ("x", "y"):
            raise ValueError("Push axis must be world x or y")
        if not all(map(isfinite, (self.start_s, self.duration_s, self.force_n))):
            raise ValueError("Push start, duration and force must be finite")
        start = 0 if self.start_s == 0 else step_count(self.start_s, period_s)
        end = start + step_count(self.duration_s, period_s)
        if end > total_steps:
            raise ValueError("Push must finish within the command schedule")
        forces = np.zeros(total_steps)
        forces[start:end] = self.force_n
        return forces


LateralPush = PlanarPush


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


def evaluate_policy_in_mujoco(
    policy: ActorCritic | ActionBlendPolicy,
    control: ControlConfig,
    schedule: tuple[CommandSegment, ...] = DEFAULT_EVAL_SCHEDULE,
    scene_path: str | Path | None = None,
    stop_on_fall: bool = True,
    foot_samples: list[FootSample] | None = None,
    video_out: Path | None = None,
    *,
    obstacle_contacts: list[ObstacleContact] | None = None,
    obstacle_clearance: list[ObstacleClearance] | None = None,
    lateral_push: LateralPush | None = None,
    motion_samples: list[MotionSample] | None = None,
    top_contact_samples: list[TopContact] | None = None,
    measure_top_contact_velocity: bool = False,
    friction_scale: float = 1.0,
    flat_forward_height: bool = False,
) -> tuple[EvalSummary, list[TrajectorySample]]:
    """Run deterministic policy rollout in headless MuJoCo over ``schedule``."""
    if not schedule:
        raise ValueError("The evaluation schedule is empty")
    if measure_top_contact_velocity and top_contact_samples is None:
        raise ValueError("Top contact velocity requires a top contact sample list")
    if any(segment.vx_m_s > control.forward_speed_limit_m_s for segment in schedule):
        raise ValueError(
            f"Schedule exceeds the checkpoint's forward speed limit of "
            f"{control.forward_speed_limit_m_s:g} m/s"
        )
    bounds = control.base_height_range_m
    for segment in schedule:
        target = segment.target_base_height_m
        if target is not None and (bounds is None or not bounds[0] <= target <= bounds[1]):
            raise ValueError("Schedule height command exceeds the checkpoint's capabilities")
    sim = Go2MuJoCoSim(scene_path=scene_path, track_obstacle_contact=obstacle_contacts is not None)
    if not isfinite(friction_scale) or friction_scale <= 0:
        raise ValueError("Friction scale must be finite and positive")
    sim.model.geom_friction[:, 0] *= friction_scale
    controller = MuJoCoPolicy(sim, policy, control, flat_forward_height=flat_forward_height)
    segment_steps = [step_count(segment.duration_s, control.period_s) for segment in schedule]
    commands = np.repeat(
        [(segment.vx_m_s, segment.vy_m_s, segment.wz_rad_s) for segment in schedule],
        segment_steps,
        axis=0,
    )
    targets = [
        segment.target_base_height_m
        for segment, steps in zip(schedule, segment_steps, strict=True)
        for _ in range(steps)
    ]
    forces = None if lateral_push is None else lateral_push.forces(control.period_s, len(commands))

    recording = FollowVideo(video_out, sim.model, control.period_s) if video_out else nullcontext()
    with recording as video:
        result = _rollout(
            controller,
            commands,
            targets,
            stop_on_fall,
            foot_samples,
            video,
            forces,
            obstacle_clearance,
            measure_height=bounds is not None,
            motion_samples=motion_samples,
            top_contact_samples=top_contact_samples,
            contact_velocity=TopContactVelocity(sim.model)
            if measure_top_contact_velocity
            else None,
            push_axis=lateral_push.world_axis if lateral_push is not None else "y",
        )
    if obstacle_contacts is not None and sim.first_obstacle_contact is not None:
        obstacle_contacts.append(sim.first_obstacle_contact)
    return result


def _rollout(
    controller: MuJoCoPolicy,
    commands: np.ndarray,
    targets: list[float | None],
    stop_on_fall: bool,
    foot_samples: list[FootSample] | None,
    video: FollowVideo | None,
    forces: np.ndarray | None,
    obstacle_clearance: list[ObstacleClearance] | None,
    *,
    measure_height: bool,
    motion_samples: list[MotionSample] | None,
    top_contact_samples: list[TopContact] | None = None,
    contact_velocity: TopContactVelocity | None = None,
    push_axis: str,
) -> tuple[EvalSummary, list[TrajectorySample]]:
    sim = controller.sim
    measure_feet = foot_samples is not None and motion_samples is not None
    terrain_sensor = (
        MuJoCoHeightSensor(sim, ((0.0, 0.0),)) if measure_height or measure_feet else None
    )
    telemetry = controller.telemetry
    foot_geoms = {}
    if any(
        output is not None
        for output in (foot_samples, obstacle_clearance, motion_samples, top_contact_samples)
    ):
        foot_geoms = {name: sim.model.geom(name).id for name in ("FL", "FR", "RL", "RR")}
    if top_contact_samples is not None:
        feet_by_id = {geom_id: name for name, geom_id in foot_geoms.items()}
        obstacle_boxes = {
            geom_id: name
            for geom_id in range(sim.model.ngeom)
            if sim.model.geom_bodyid[geom_id] == 0
            and sim.model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_BOX
            and (name := sim.model.geom(geom_id).name or "").startswith("stride_obstacle_")
        }
    far_edge_x_m = None
    first_all_feet_clear_s = None
    position_probe = None
    if obstacle_clearance is not None:
        far_edge_x_m = sim.last_obstacle_far_x_m()
        foot_ids = list(foot_geoms.values())
        if not np.all(sim.model.geom_type[foot_ids] == mujoco.mjtGeom.mjGEOM_SPHERE):
            raise ValueError("Obstacle clearance requires spherical foot collision geometries")
        foot_radii_m = sim.model.geom_size[foot_ids, 0]
    samples: list[TrajectorySample] = []
    first_fall_s = None
    finite = telemetry.is_finite
    final_pos = telemetry.base_pos_m
    distance_xy_m = 0.0
    min_base_z_m = float(final_pos[2])

    for tick, cmd in enumerate(commands):
        if not finite:
            break
        if forces is not None:
            sim.set_base_planar_force(forces[tick], axis=push_axis)
        try:
            telemetry = controller.step(cmd, target_base_height_m=targets[tick])
        except FloatingPointError:
            finite = False
            break
        measured = body_velocity(telemetry)
        up = gravity_z(telemetry)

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
                meas_vx_m_s=float(measured[0]),
                meas_vy_m_s=float(measured[1]),
                meas_wz_rad_s=float(measured[2]),
                base_x_m=float(final_pos[0]),
                base_y_m=float(final_pos[1]),
                base_z_m=base_z,
                proj_gravity_z=up,
                cmd_base_height_m=controller.target_base_height_m if measure_height else None,
                meas_base_height_m=float(terrain_sensor.measure(telemetry)[0])
                if measure_height
                else None,
            )
        )

        if video is not None:
            video.write(sim.data, final_pos)
        torso_contact = False
        refreshed_positions = (
            first_fall_s is None
            or foot_samples is not None
            or motion_samples is not None
            or top_contact_samples is not None
        )
        if refreshed_positions:
            torso_contact = sim.base_has_external_contact()
        if foot_samples is not None:
            foot_samples.extend(
                _foot_samples(
                    sim, foot_geoms, telemetry.sim_time_s, terrain_sensor if measure_feet else None
                )
            )
        if motion_samples is not None:
            motion_samples.append(_motion_sample(sim, foot_geoms, telemetry))
        if top_contact_samples is not None:
            if contact_velocity is not None:
                contact_velocity.update(sim.data)
            top_contact_samples.extend(
                sample_top_contacts(
                    sim.data,
                    feet_by_id,
                    obstacle_boxes,
                    tick + 1,
                    contact_velocity=contact_velocity,
                )
            )
        if far_edge_x_m is not None and first_all_feet_clear_s is None:
            data = sim.data
            if not refreshed_positions:
                # A continued rollout skips torso contact checks after the first fall.
                # Read the integrated pose without changing the simulation data.
                if position_probe is None:
                    position_probe = mujoco.MjData(sim.model)
                position_probe.qpos[:] = data.qpos
                position_probe.mocap_pos[:] = data.mocap_pos
                position_probe.mocap_quat[:] = data.mocap_quat
                mujoco.mj_kinematics(sim.model, position_probe)
                data = position_probe
            trailing_edges_x_m = data.geom_xpos[foot_ids, 0] - foot_radii_m
            if np.all(trailing_edges_x_m > far_edge_x_m):
                first_all_feet_clear_s = telemetry.sim_time_s
        if first_fall_s is None and (up > -0.5 or torso_contact):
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

    survival_time_s = (
        first_fall_s if first_fall_s is not None else len(samples) * controller.period_s
    )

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
    if obstacle_clearance is not None and far_edge_x_m is not None:
        obstacle_clearance.append(ObstacleClearance(far_edge_x_m, first_all_feet_clear_s))
    return summary, samples


def _foot_samples(
    sim: Go2MuJoCoSim,
    foot_geoms: dict[str, int],
    sim_time_s: float,
    terrain_sensor: MuJoCoHeightSensor | None,
) -> list[FootSample]:
    """Read foot sphere centers and contacts after the simulator refreshes collisions."""
    touching = set()
    geom_roots = sim.model.body_rootid[sim.model.geom_bodyid]
    for contact in sim.data.contact:
        first, second = contact.geom
        if contact.dist <= 0 and min(first, second) >= 0:
            if geom_roots[first] != geom_roots[second]:
                touching.update((first, second))
    ids = list(foot_geoms.values())
    centers = sim.data.geom_xpos[ids]
    clearances = [None] * len(ids)
    if terrain_sensor is not None:
        ground = terrain_sensor.surface_heights(centers[:, :2], ray_z_m=centers[:, 2].max() + 1.0)
        clearances = (centers[:, 2] - sim.model.geom_size[ids, 0] - ground).tolist()
    return [
        FootSample(sim_time_s, name, *map(float, center), geom_id in touching, clearance)
        for (name, geom_id), center, clearance in zip(
            foot_geoms.items(), centers, clearances, strict=True
        )
    ]


def _motion_sample(
    sim: Go2MuJoCoSim, foot_geoms: dict[str, int], telemetry: StepTelemetry
) -> MotionSample:
    roots = sim.model.body_rootid[sim.model.geom_bodyid]
    feet = foot_geoms.values()
    nonfoot_contact = False
    for contact in sim.data.contact:
        first, second = contact.geom
        if contact.dist > 0 or min(first, second) < 0:
            continue
        if roots[second] == 0:
            first, second = second, first
        if roots[first] == 0 and roots[second] != 0 and second not in feet:
            nonfoot_contact = True
            break

    joint_at_limit = 0
    for name, angle in telemetry.joint_pos_rad.items():
        joint_id = sim.joint_name_to_id[name]
        if sim.model.jnt_limited[joint_id]:
            lower, upper = sim.model.jnt_range[joint_id]
            joint_at_limit += int(angle - lower <= 0.015 or upper - angle <= 0.015)
    joint_velocity = np.fromiter(telemetry.joint_vel_rad_s.values(), dtype=np.float64)
    w, x, y, z = telemetry.base_quat_wxyz
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    return MotionSample(
        sim_time_s=telemetry.sim_time_s,
        joint_speed_rms_rad_s=float(np.sqrt(np.mean(joint_velocity**2))),
        roll_rate_rad_s=float(telemetry.base_angular_vel_rad_s[0]),
        pitch_rate_rad_s=float(telemetry.base_angular_vel_rad_s[1]),
        nonfoot_terrain_contact=nonfoot_contact,
        joints_at_limit=joint_at_limit,
        actuator_torque_nm=tuple(map(float, telemetry.actuator_ctrl_nm)),
        pitch_rad=float(pitch),
        base_quat_wxyz=tuple(map(float, telemetry.base_quat_wxyz)),
        hip_abduction_rad=tuple(
            float(telemetry.joint_pos_rad[name])
            for name in GO2_JOINT_NAMES
            if name.endswith("_hip_joint")
        ),
    )


def evaluate_checkpoint_in_mujoco(
    checkpoint_path: str | Path,
    schedule: tuple[CommandSegment, ...] = DEFAULT_EVAL_SCHEDULE,
    scene_path: str | Path | None = None,
    stop_on_fall: bool = True,
    foot_samples: list[FootSample] | None = None,
    video_out: Path | None = None,
    *,
    obstacle_contacts: list[ObstacleContact] | None = None,
    obstacle_clearance: list[ObstacleClearance] | None = None,
    lateral_push: LateralPush | None = None,
    motion_samples: list[MotionSample] | None = None,
    flat_forward_height: bool = False,
) -> tuple[EvalSummary, list[TrajectorySample]]:
    """Load a checkpoint from disk and evaluate it in headless MuJoCo."""
    policy, control = load_mujoco_policy(checkpoint_path)
    return evaluate_policy_in_mujoco(
        policy=policy,
        control=control,
        schedule=schedule,
        scene_path=scene_path,
        stop_on_fall=stop_on_fall,
        foot_samples=foot_samples,
        video_out=video_out,
        lateral_push=lateral_push,
        motion_samples=motion_samples,
        flat_forward_height=flat_forward_height,
        obstacle_contacts=obstacle_contacts,
        obstacle_clearance=obstacle_clearance,
    )


def save_trajectory_csv(path: str | Path, samples: list[TrajectorySample]) -> Path:
    return _save_csv(path, samples, TrajectorySample)


def save_foot_trajectory_csv(path: str | Path, samples: list[FootSample]) -> Path:
    return _save_csv(path, samples, FootSample)


def save_motion_trajectory_csv(path: str | Path, samples: list[MotionSample]) -> Path:
    return _save_csv(path, samples, MotionSample)


def route_completed(
    samples: list[TrajectorySample], *, goal_x_m: float, half_width_m: float
) -> bool:
    """Report reaching the finish before leaving the route's lateral bounds."""
    for sample in samples:
        if abs(sample.base_y_m) > half_width_m:
            return False
        if sample.base_x_m >= goal_x_m:
            return True
    return False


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
    parser.add_argument(
        "--flat-forward-height",
        action="store_true",
        help="Flatten the actor's forward heights to the ground height under the base",
    )
    parser.add_argument("--video-out", type=Path, help="Optional path to write an MP4 follow view.")
    parser.add_argument(
        "--lateral-push",
        type=float,
        nargs=3,
        metavar=("START_S", "DURATION_S", "FORCE_N"),
        help="Apply a fixed world-Y force during the specified time interval.",
    )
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
    lateral_push = None if args.lateral_push is None else LateralPush(*args.lateral_push)
    obstacles = [] if args.track_obstacle_contact else None
    clearance = (
        [] if scenario is not None and scenario["terrain"] in ("obstacles", "stairs") else None
    )
    summary, samples = evaluate_checkpoint_in_mujoco(
        checkpoint_path=args.checkpoint,
        schedule=schedule,
        scene_path=scene_path,
        stop_on_fall=not args.no_stop_on_fall,
        foot_samples=feet,
        video_out=args.video_out,
        lateral_push=lateral_push,
        obstacle_contacts=obstacles,
        obstacle_clearance=clearance,
        flat_forward_height=args.flat_forward_height,
    )
    result = asdict(summary)
    if args.flat_forward_height:
        result["flat_forward_height"] = True
    if lateral_push is not None:
        result["lateral_push"] = asdict(lateral_push)
    if obstacles is not None:
        result["first_obstacle_contact"] = asdict(obstacles[0]) if obstacles else None
    if clearance is not None:
        result["obstacle_clearance"] = asdict(clearance[0])
    if scenario is not None:
        result["scenario"] = scenario
        result["route_completed"] = route_completed(
            samples,
            goal_x_m=scenario["route_goal_x_m"],
            half_width_m=scenario["route_half_width_m"],
        )
    metrics = json.dumps(result, indent=2, allow_nan=False)
    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(metrics + "\n")
    if args.trajectory_out is not None:
        save_trajectory_csv(args.trajectory_out, samples)

    if args.foot_trajectory_out is not None:
        save_foot_trajectory_csv(args.foot_trajectory_out, feet)

    print(metrics)
    return 0 if summary.finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
