"""Score the Go2 control and terrain acceptance cases in MuJoCo."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest
from math import ceil
from pathlib import Path

import numpy as np

from go2_stride.interface import STANDING_HEIGHT_TARGET_M, ControlConfig
from go2_stride.mujoco.control import step_count
from go2_stride.mujoco.eval import (
    CommandSegment,
    FootSample,
    MotionSample,
    ObstacleClearance,
    PlanarPush,
    TrajectorySample,
    evaluate_policy_in_mujoco,
    route_completed,
    save_foot_trajectory_csv,
    save_motion_trajectory_csv,
    save_trajectory_csv,
)
from go2_stride.mujoco.sim import ObstacleContact
from go2_stride.mujoco.terrain import TERRAIN_SETS, generate_terrain
from go2_stride.rl.policy import load_policy

SPLITS = {"dev": "rough-development", "held-out": "rough-held-out"}
STOP = CommandSegment(2.0, 0, 0, 0)
STAND_LIMITS = {
    "horizontal_speed_rms_m_s": 0.08,
    "yaw_speed_rms_rad_s": 0.10,
    "four_feet_contact_fraction": 0.98,
    "foot_lifts": 0,
    "joint_speed_rms_rad_s": 0.30,
    "support_slip_p95_m_s": 0.06,
}


@dataclass(frozen=True)
class Case:
    terrain: str
    segments: tuple[tuple[str, CommandSegment], ...]
    route: bool = False
    terrain_stop: bool = False
    push: PlanarPush | None = None
    friction_scale: float = 1.0
    extreme: bool = False
    supplementary: bool = False
    scene: str | None = None
    scene_overrides: dict | None = None
    descending: bool = False
    stair_descent: bool = False
    gate_motion_tracking: bool = True
    route_goal_x_m: float | None = None


STAIRS_DOWN = Case(
    "stairs",
    (("stand", STOP), ("descent", CommandSegment(7, 0.34, 0, 0)), ("stand", STOP)),
    route=True,
    supplementary=True,
    scene="stairs-down",
    descending=True,
)


def cases(split: str) -> dict[str, Case | dict[str, Case]]:
    parameters, _ = TERRAIN_SETS[SPLITS[split]]
    flat = {
        "stand": Case("flat", (("stand", STOP),)),
        "stop-after-lateral": Case(
            "flat", (("lateral", CommandSegment(2, 0, 0.35, 0)), ("stand", STOP))
        ),
        "stop-after-yaw": Case("flat", (("yaw", CommandSegment(2, 0, 0, -0.9)), ("stand", STOP))),
        "walk-and-trot": Case(
            "flat",
            (
                ("stand", STOP),
                ("walk", CommandSegment(2, 0.4, 0, 0)),
                ("trot", CommandSegment(3, 0.9, 0, 0)),
                ("stand", STOP),
            ),
        ),
        "running-stop": Case(
            "flat",
            (
                ("walk", CommandSegment(2, 0.4, 0, 0)),
                ("trot", CommandSegment(2, 0.9, 0, 0)),
                ("run", CommandSegment(2, 1.5, 0, 0)),
                ("run", CommandSegment(2, 2, 0, 0)),
                ("stand", STOP),
            ),
        ),
        "speed-change": Case(
            "flat",
            (
                ("run", CommandSegment(2, 1.6, 0, 0)),
                ("turn-running", CommandSegment(2, 1.6, -0.30, 0.9)),
                ("reverse", CommandSegment(2, -0.75, 0.0, 0)),
                ("lateral", CommandSegment(2, 0, 0.35, 0)),
                ("stand", STOP),
            ),
        ),
        "six-directions": Case(
            "flat",
            tuple(
                (name, CommandSegment(2.0, *cmd))
                for name, cmd in (
                    ("forward", (0.6, 0, 0)),
                    ("left", (0, 0.35, 0)),
                    ("right", (0, -0.35, 0)),
                    ("left-yaw", (0, 0, 0.9)),
                    ("right-yaw", (0, 0, -0.9)),
                    ("reverse", (-0.75, 0, 0)),
                    ("combined", (-0.45, 0.25, -0.65)),
                    ("stand", (0, 0, 0)),
                )
            ),
        ),
        "height": Case(
            "flat",
            (
                ("stand", STOP),
                ("crouch", CommandSegment(2, 0, 0, 0, 0.21)),
                ("rise", STOP),
                ("low-walk", CommandSegment(2, 0.4, 0, 0, 0.22)),
                ("rise-while-walking", CommandSegment(2, 0.4, 0, 0, 0.27)),
                ("stand", STOP),
            ),
        ),
    }
    approach = ceil((parameters.start_x_m + 0.38) / (0.45 * 0.02)) * 0.02
    terrain = {}
    for kind in ("ramp", "stairs", "obstacles", "rough", "rubble"):
        terrain[kind] = Case(
            kind,
            (
                ("approach", CommandSegment(approach, 0.45, 0, 0)),
                ("terrain-stop", STOP),
                ("left-oblique", CommandSegment(0.8, 0.40, 0.10, 0.30)),
                ("right-oblique", CommandSegment(0.8, 0.50, -0.10, -0.30)),
                ("finish", CommandSegment(6, 0.50, 0, 0)),
                ("stand", STOP),
            ),
            route=True,
            terrain_stop=True,
        )
    # The finish segment keeps commanding 0.5 m/s for 6 s, so the stair top
    # platform must extend past the commanded distance instead of ending early.
    terrain["stairs"] = replace(
        terrain["stairs"], scene_overrides={"stair_platform_m": 4.0}
    )
    perturbation = (
        ("approach", CommandSegment(approach, 0.45, 0, 0)),
        ("impulse", CommandSegment(1, 0.52, 0, 0)),
        ("recover", CommandSegment(5, 0.52, 0, 0)),
        ("stand", STOP),
    )
    wait = ("wait", CommandSegment(0.6, 0, 0, 0))
    straight_through = (wait, ("cross", CommandSegment(8, 0.9, 0, 0)))
    return {
        **flat,
        **terrain,
        "push-left": Case("rough", perturbation, route=True, push=PlanarPush(approach, 0.16, 35)),
        "push-forward": Case(
            "rubble", perturbation, route=True, push=PlanarPush(approach, 0.16, 35, "x")
        ),
        "low-friction": replace(terrain["rough"], friction_scale=0.55),
        "high-friction": replace(terrain["ramp"], friction_scale=1.4),
        "extreme": Case(
            "stairs",
            (
                ("stand", STOP),
                ("forward", CommandSegment(0.6, 2, 0, 0)),
                ("full-stick", CommandSegment(3, 2, 0.5, 1.5)),
            ),
            extreme=True,
            scene_overrides=terrain["stairs"].scene_overrides,
        ),
        # Same ramp course and gates with the landing platform extended, so ramp
        # tracking is reported separately from the 169 mm drop at the platform edge.
        "ramp-platform": replace(
            terrain["ramp"],
            supplementary=True,
            scene="ramp-platform",
            scene_overrides={"ramp_platform_m": 4.0},
        ),
        "high-speed-whip": Case(
            "flat",
            (
                wait,
                ("sprint", CommandSegment(2, 2.5, 0, 0)),
                ("left-turn", CommandSegment(2, 2, 0, 1.5)),
                ("right-turn", CommandSegment(2, 2, 0, -1.5)),
                ("reverse", CommandSegment(2, -1, 0, 0)),
                ("stand", STOP),
            ),
            gate_motion_tracking=False,
        ),
        "high-speed-slalom": Case(
            "flat",
            (
                wait,
                *(
                    (f"slalom-{index}", CommandSegment(1, 2.2, sign * 0.5, sign * 1.2))
                    for index, sign in enumerate((1, -1, 1, -1), start=1)
                ),
                ("stand", replace(STOP, duration_s=1.5)),
            ),
            gate_motion_tracking=False,
        ),
        "ramp-sprint-through": Case(
            "ramp",
            (wait, ("cross", CommandSegment(3, 2.8, 0, 0)), ("stand", STOP)),
            route=True,
            gate_motion_tracking=False,
            route_goal_x_m=parameters.start_x_m
            + parameters.ramp_run_m
            + parameters.ramp_platform_m
            + 0.35,
        ),
        "terrain-straight-through": {
            kind: Case(
                kind,
                straight_through,
                route=True,
                stair_descent=kind == "stairs",
                gate_motion_tracking=False,
            )
            for kind in ("stairs", "obstacles", "rough", "rubble")
        },
    }


def _contacts(feet: list[FootSample]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray([point.contact for point in feet]).reshape(-1, 4),
        np.asarray(
            [(point.center_x_m, point.center_y_m, point.center_z_m) for point in feet]
        ).reshape(-1, 4, 3),
    )


def _rms(values) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _p95_slip(contacts: np.ndarray, foot_positions: np.ndarray, period_s: float) -> float | None:
    support = contacts[1:] & contacts[:-1]
    speeds = np.linalg.norm(np.diff(foot_positions[..., :2], axis=0), axis=-1) / period_s
    return float(np.percentile(speeds[support], 95)) if support.any() else None


def score_stand(
    rows: list[TrajectorySample],
    feet: list[FootSample],
    motion: list[MotionSample],
    period_s: float,
) -> dict:
    contacts, positions = _contacts(feet)
    # Count sustained lift starts, ignoring a missing contact sample from the solver.
    airborne = ~contacts
    lifted = airborne[1:] & airborne[:-1]
    starts = lifted & ~np.vstack((np.zeros((1, 4), dtype=bool), lifted[:-1]))
    speed = np.linalg.norm([(row.meas_vx_m_s, row.meas_vy_m_s) for row in rows], axis=1)
    yaw = np.array([row.meas_wz_rad_s for row in rows])
    joint_speed = np.array([row.joint_speed_rms_rad_s for row in motion])
    metrics = {
        "horizontal_speed_rms_m_s": _rms(speed),
        "yaw_speed_rms_rad_s": _rms(yaw),
        "four_feet_contact_fraction": float(contacts.all(axis=1).mean()),
        "foot_lifts": int(starts.sum()),
        "joint_speed_rms_rad_s": _rms(joint_speed),
        "support_slip_p95_m_s": _p95_slip(contacts, positions, period_s),
    }
    reasons = [
        name
        for name, limit in STAND_LIMITS.items()
        if (
            metrics[name] is None
            or (
                metrics[name] < limit
                if name == "four_feet_contact_fraction"
                else metrics[name] > limit
            )
        )
    ]
    worst = np.argmax((~contacts).sum(axis=1) + np.minimum(joint_speed, 10.0) / 11)
    return {"metrics": metrics, "reasons": reasons, "worst_time_s": rows[worst].sim_time_s}


def score_motion(
    rows: list[TrajectorySample],
    feet: list[FootSample],
    motion: list[MotionSample],
    period_s: float,
    segment: CommandSegment,
    phase: str,
) -> dict:
    contacts, positions = _contacts(feet)
    target = np.array([segment.vx_m_s, segment.vy_m_s, segment.wz_rad_s])
    velocity = np.array([(row.meas_vx_m_s, row.meas_vy_m_s, row.meas_wz_rad_s) for row in rows])
    error = velocity - target
    tolerance = np.maximum(np.abs(target) * 0.25, (0.15, 0.13, 0.24))
    rmse = np.sqrt(np.mean(error**2, axis=0))
    reasons = [
        f"{axis}_rmse"
        for axis, flag in zip(("vx", "vy", "yaw"), rmse > tolerance, strict=True)
        if flag
    ]
    landings = contacts[1:] & ~contacts[:-1]
    departures = ~contacts[1:] & contacts[:-1]
    swing_count = landings.sum(axis=0)
    stance_counts = contacts.sum(axis=0)
    diagonal_a = ((contacts[:, 0] & contacts[:, 3]) & (~contacts[:, 1] & ~contacts[:, 2])).mean()
    diagonal_b = ((contacts[:, 1] & contacts[:, 2]) & (~contacts[:, 0] & ~contacts[:, 3])).mean()
    stride_m = {}
    foot_names = ("FL", "FR", "RL", "RR")
    for i, name in enumerate(foot_names):
        ticks = np.flatnonzero(landings[:, i]) + 1
        displacement = np.diff(positions[ticks, i, :2], axis=0)
        stride_m[name] = (
            float(np.linalg.norm(displacement, axis=1).mean()) if len(displacement) else None
        )
    metrics = {
        "velocity_rmse": rmse.tolist(),
        "stance_fraction_by_foot": (stance_counts / len(rows)).tolist(),
        "airborne_fraction": float((~contacts.any(axis=1)).mean()),
        "diagonal_support_fraction": [float(diagonal_a), float(diagonal_b)],
        "cadence_hz_by_foot": (swing_count / (len(rows) * period_s)).tolist(),
        "mean_stride_m": stride_m,
        "support_slip_p95_m_s": _p95_slip(contacts, positions, period_s),
        "roll_pitch_rate_rms_rad_s": _rms(
            [(row.roll_rate_rad_s, row.pitch_rate_rad_s) for row in motion]
        ),
        "brief_swings_by_foot": (landings[1:] & departures[:-1]).sum(axis=0).tolist(),
        "left_right_stance_fraction_difference": [
            float(abs(stance_counts[left] - stance_counts[right]) / len(rows))
            for left, right in ((0, 1), (2, 3))
        ],
    }
    clearance = np.array([point.clearance_m for point in feet]).reshape(-1, 4)
    swing = ~contacts[1:]
    foot_speed = np.linalg.norm(np.diff(positions[..., :2], axis=0), axis=-1) / period_s
    low_moving_swing = swing & (clearance[1:] < 0.015) & (foot_speed > 0.1)
    metrics["low_swing_clearance_fraction"] = (
        float(low_moving_swing.sum() / swing.sum()) if swing.any() else None
    )
    if phase == "trot" and (
        min(diagonal_a, diagonal_b) < 0.08 or abs(diagonal_a - diagonal_b) > 0.25
    ):
        reasons.append("diagonal_trot")
    if phase == "run" and (swing_count.min() < 2 or min(1 - contacts.mean(axis=0)) < 0.12):
        reasons.append("running_foot_cycles")
    severity = np.max(np.abs(error) / tolerance, axis=1)
    if phase in ("crouch", "rise", "low-walk", "rise-while-walking"):
        actual = np.array([row.meas_base_height_m for row in rows], dtype=float)
        target_height = segment.target_base_height_m or STANDING_HEIGHT_TARGET_M
        height_error = np.abs(actual - target_height)
        metrics["height_rmse_m"] = _rms(height_error)
        severity = np.maximum(severity, height_error / 0.035)
        severity += [row.nonfoot_terrain_contact + bool(row.joints_at_limit) for row in motion]
        metrics["nonfoot_terrain_contact_ticks"] = sum(
            row.nonfoot_terrain_contact for row in motion
        )
        metrics["joint_limit_ticks"] = sum(row.joints_at_limit > 0 for row in motion)
        if metrics["height_rmse_m"] > 0.035:
            reasons.append("height_tracking")
        if metrics["nonfoot_terrain_contact_ticks"]:
            reasons.append("nonfoot_terrain_contact")
        if metrics["joint_limit_ticks"]:
            reasons.append("joint_limit")
    worst = np.argmax(severity)
    return {"metrics": metrics, "reasons": reasons, "worst_time_s": rows[worst].sim_time_s}


def _missing_capability(case: Case, control: ControlConfig) -> list[str]:
    reasons = []
    if max(segment.vx_m_s for _, segment in case.segments) > control.forward_speed_limit_m_s:
        reasons.append("forward_command_limit")
    heights = [
        segment.target_base_height_m
        for _, segment in case.segments
        if segment.target_base_height_m is not None
    ]
    bounds = control.base_height_range_m
    if heights and (bounds is None or min(heights) < bounds[0] or max(heights) > bounds[1]):
        reasons.append("base_height_command_unavailable")
    return reasons


def evaluate_case(
    case: Case,
    policy,
    control: ControlConfig,
    output: Path,
    split: str,
    *,
    video: bool,
    flat_forward_height: bool,
) -> dict:
    missing = _missing_capability(case, control)
    if missing:
        return {"passed": False, "reasons": missing, "rollout": None}
    scene_dir = output.parent / "scenes" / (case.scene or case.terrain)
    scene = (
        scene_dir / "scene.xml"
        if scene_dir.is_dir()
        else generate_terrain(
            scene_dir,
            case.terrain,
            SPLITS[split],
            parameter_overrides=case.scene_overrides or {},
            descending=case.descending,
            stair_descent=case.stair_descent,
        )
    )
    scenario = json.loads((scene.parent / "terrain.json").read_text())
    if case.route_goal_x_m is not None:
        scenario["route_goal_x_m"] = case.route_goal_x_m
    schedule = tuple(
        replace(segment, target_base_height_m=STANDING_HEIGHT_TARGET_M)
        if phase == "rise" and segment.target_base_height_m is None
        else segment
        for phase, segment in case.segments
    )
    feet: list[FootSample] = []
    motion: list[MotionSample] = []
    clearance: list[ObstacleClearance] | None = (
        [] if case.terrain in ("stairs", "obstacles") and not case.descending else None
    )
    contacts: list[ObstacleContact] = []
    rollout, trajectory = evaluate_policy_in_mujoco(
        policy,
        control,
        schedule,
        scene,
        stop_on_fall=True,
        foot_samples=feet,
        motion_samples=motion,
        obstacle_contacts=contacts,
        flat_forward_height=flat_forward_height,
        obstacle_clearance=clearance,
        lateral_push=case.push,
        friction_scale=case.friction_scale,
        spawn_surface_height_m=scenario.get("spawn_surface_height_m", 0.0),
    )
    save_trajectory_csv(output / "velocity.csv", trajectory)
    save_foot_trajectory_csv(output / "feet.csv", feet)
    save_motion_trajectory_csv(output / "body.csv", motion)
    reasons = []
    complete = rollout.completed_steps == rollout.total_steps
    if not rollout.finite:
        reasons.append("nonfinite")
    if rollout.fell and not case.extreme:
        reasons.append("fell")
    if not complete and not case.extreme:
        reasons.append("incomplete")

    phases = []
    tick = 0
    for phase, segment in case.segments:
        last = tick + step_count(segment.duration_s, control.period_s)
        first = tick + (last - tick) // 2
        if last > len(trajectory):
            phases.append({"phase": phase, "reasons": ["incomplete_window"], "worst_time_s": None})
            tick = last
            continue
        window, supported, state = (
            trajectory[first:last],
            feet[first * 4 : last * 4],
            motion[first:last],
        )
        if phase in ("stand", "terrain-stop"):
            verdict = score_stand(window, supported, state, control.period_s)
            if phase == "terrain-stop":
                parameters = scenario["parameters"]
                start = parameters["start_x_m"]
                length = (
                    parameters["ramp_run_m"]
                    if case.terrain == "ramp"
                    else scenario["route_goal_x_m"] - start - 0.15
                )
                if not all(start < row.base_x_m < start + length for row in window):
                    verdict["reasons"].append("stop_outside_terrain")
        else:
            verdict = score_motion(window, supported, state, control.period_s, segment, phase)
            if not case.gate_motion_tracking:
                verdict["reasons"] = []
        worst_tick = round(verdict["worst_time_s"] / control.period_s)
        phases.append({"phase": phase, "worst_video_frame": worst_tick - 1, **verdict})
        if not case.extreme:
            reasons.extend(f"{phase}/{reason}" for reason in verdict["reasons"])
        tick = last

    route_met = None
    if case.route:
        route_met = route_completed(
            trajectory,
            goal_x_m=scenario["route_goal_x_m"],
            half_width_m=scenario["route_half_width_m"],
        )
        if not route_met:
            reasons.append("route")
    if case.push is not None:
        push_tick = step_count(case.push.start_s, control.period_s)
        if push_tick >= len(trajectory):
            reasons.append("push_not_exercised")
        elif trajectory[push_tick - 1].base_x_m < scenario["parameters"]["start_x_m"]:
            reasons.append("push_before_terrain")
    if case.route and clearance and clearance[0].first_all_feet_clear_s is None:
        reasons.append("all_feet_clearance")
    if case.extreme:
        full_start = sum(step_count(seg.duration_s, control.period_s) for seg in schedule[:-1])
        full_stick = [
            row
            for row in trajectory[full_start:]
            if row.cmd_vy_m_s == 0.5 and row.cmd_wz_rad_s == 1.5
        ]
        zero_schedule = (*schedule[:-1], replace(STOP, duration_s=schedule[-1].duration_s))
        torque_delta = None
        compared_ticks = 0
        zero_completed_ticks = None
        if not full_stick:
            reasons.append("full_stick_not_exercised")
        else:
            zero_motion: list[MotionSample] = []
            _, zero_trajectory = evaluate_policy_in_mujoco(
                policy,
                control,
                zero_schedule,
                scene,
                motion_samples=zero_motion,
                flat_forward_height=flat_forward_height,
            )
            zero_completed_ticks = len(zero_trajectory)
            paired_end = min(len(zero_motion), len(motion), full_start + 10)
            full_torque = [row.actuator_torque_nm for row in motion[full_start:paired_end]]
            zero_torque = [row.actuator_torque_nm for row in zero_motion[full_start:paired_end]]
            compared_ticks = len(full_torque)
            torque_delta = _rms(np.array(full_torque) - zero_torque) if full_torque else None
            if torque_delta is None or torque_delta < 0.5:
                reasons.append("no_measurable_command_response")

        _, flat_full = evaluate_policy_in_mujoco(
            policy, control, schedule, flat_forward_height=flat_forward_height
        )
        _, flat_zero = evaluate_policy_in_mujoco(
            policy, control, zero_schedule, flat_forward_height=flat_forward_height
        )
        flat_end = min(
            len(flat_full), len(flat_zero), full_start + step_count(0.6, control.period_s)
        )
        flat_delta = None
        if flat_end > full_start:
            flat_delta = np.mean(
                [
                    (
                        full.meas_vx_m_s - zero.meas_vx_m_s,
                        full.meas_vy_m_s - zero.meas_vy_m_s,
                        full.meas_wz_rad_s - zero.meas_wz_rad_s,
                    )
                    for full, zero in zip(
                        flat_full[full_start:flat_end],
                        flat_zero[full_start:flat_end],
                        strict=True,
                    )
                ],
                axis=0,
            ).tolist()
        if flat_delta is None or np.any(np.array(flat_delta) < (0.20, 0.065, 0.18)):
            reasons.append("no_signed_flat_control_response")
        phases.append(
            {
                "phase": "operator-intent",
                "full_stick_ticks": len(full_stick),
                "first_full_stick_s": full_stick[0].sim_time_s if full_stick else None,
                "torque_delta_vs_zero_rms_nm": torque_delta,
                "compared_ticks": compared_ticks,
                "zero_branch_completed_ticks": zero_completed_ticks,
                "flat_paired_mean_velocity_delta": flat_delta,
                "flat_compared_ticks": max(0, flat_end - full_start),
                "fall_s": rollout.survival_time_s if rollout.fell else None,
            }
        )
    if video and (reasons or case.extreme) and trajectory:
        evaluate_policy_in_mujoco(
            policy,
            control,
            schedule,
            scene,
            video_out=output / "failure.mp4",
            flat_forward_height=flat_forward_height,
            lateral_push=case.push,
            friction_scale=case.friction_scale,
            spawn_surface_height_m=scenario.get("spawn_surface_height_m", 0.0),
        )
    payload = asdict(rollout)
    payload["scene_path"] = str(scene.relative_to(output.parent))
    protocol = asdict(case)
    for field, default in (
        ("descending", False),
        ("stair_descent", False),
        ("gate_motion_tracking", True),
        ("route_goal_x_m", None),
    ):
        if protocol[field] == default:
            protocol.pop(field)
    return {
        "passed": not reasons,
        "reasons": reasons,
        "protocol": protocol,
        "scenario": scenario,
        "rollout": payload,
        "clearance": asdict(clearance[0]) if clearance else None,
        "route_completed": route_met,
        "first_obstacle_contact": asdict(contacts[0]) if contacts else None,
        "phases": phases,
    }


def evaluate_entry(
    entry: Case | dict[str, Case],
    policy,
    control: ControlConfig,
    output: Path,
    split: str,
    *,
    video: bool,
    flat_forward_height: bool,
) -> dict:
    if isinstance(entry, Case):
        return evaluate_case(
            entry,
            policy,
            control,
            output,
            split,
            video=video,
            flat_forward_height=flat_forward_height,
        )
    subcases = {
        name: evaluate_case(
            case,
            policy,
            control,
            output / name,
            split,
            video=video,
            flat_forward_height=flat_forward_height,
        )
        for name, case in entry.items()
    }
    reasons = [
        f"{name}/{reason}" for name, result in subcases.items() for reason in result["reasons"]
    ]
    return {"passed": not reasons, "reasons": reasons, "subcases": subcases}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    development = cases("dev")
    running_stop = development["running-stop"]
    sprint_stop = replace(
        running_stop,
        segments=(
            *running_stop.segments[:-1],
            ("run", CommandSegment(2, 2.8, 0, 0)),
            running_stop.segments[-1],
        ),
        supplementary=True,
    )
    optional_development = {"stairs-down": STAIRS_DOWN, "sprint-stop": sprint_stop}
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument(
        "--case",
        choices=(*development, *optional_development),
        action="append",
        help="Repeat to select cases, including opt-in stairs-down and sprint-stop diagnostics",
    )
    parser.add_argument("--no-video", action="store_true", help="Skip rendering failed cases")
    parser.add_argument(
        "--flat-forward-height",
        action="store_true",
        help="Replace forward geometry with a flat surface under the base",
    )
    args = parser.parse_args(argv)
    for name in args.case or ():
        if args.split != "dev" and name in optional_development:
            parser.error(f"{name} is available only on the development split")
    policy, control = load_policy(args.checkpoint)
    if args.flat_forward_height and not policy.config.forward_height_probes_m:
        parser.error("--flat-forward-height requires a checkpoint with forward height probes")
    args.output.mkdir(parents=True, exist_ok=False)
    with args.checkpoint.open("rb") as checkpoint:
        digest = file_digest(checkpoint, "sha256").hexdigest()
    available = cases(args.split)
    selected = args.case or tuple(available)
    available.update(
        (name, optional_development[name]) for name in selected if name in optional_development
    )
    results = {}
    for name in dict.fromkeys(selected):
        results[name] = evaluate_entry(
            available[name],
            policy,
            control,
            args.output / name,
            args.split,
            video=not args.no_video,
            flat_forward_height=args.flat_forward_height,
        )
        reasons = results[name]["reasons"]
        print(f"{name}: {'FAIL ' + ', '.join(reasons) if reasons else 'PASS'}", flush=True)
    acceptance = [
        result
        for name, result in results.items()
        if isinstance(available[name], dict)
        or not (available[name].extreme or available[name].supplementary)
    ]
    groups = {
        "standing": ("stand", "stop-after-lateral", "stop-after-yaw"),
        "speed_and_direction": (
            "walk-and-trot",
            "running-stop",
            "speed-change",
            "six-directions",
            "high-speed-whip",
            "high-speed-slalom",
        ),
        "height": ("height",),
        "terrain": (
            "ramp",
            "stairs",
            "obstacles",
            "rough",
            "rubble",
            "ramp-sprint-through",
            "terrain-straight-through",
        ),
        "perturbation": ("push-left", "push-forward", "low-friction", "high-friction"),
        "operator": ("extreme",),
        "supplementary": ("ramp-platform", *optional_development),
    }
    grouped = {
        name: {
            "passed": sum(results[case]["passed"] for case in listed if case in results),
            "total": sum(case in results for case in listed),
        }
        for name, listed in groups.items()
    }
    report = {
        "checkpoint_sha256": digest,
        "split": args.split,
        "groups": grouped,
        "forward_height": "flat" if args.flat_forward_height else "actual",
        "acceptance": {
            "passed": sum(result["passed"] for result in acceptance),
            "total": len(acceptance),
        },
        "results": results,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
