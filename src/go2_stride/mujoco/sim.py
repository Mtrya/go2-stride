"""Headless MuJoCo simulation interface for Unitree Go2.

Loads the pinned Unitree Go2 MuJoCo Menagerie scene (or an explicit MJCF path),
resolves actuator-to-joint mappings by joint name, and steps the simulation from
joint-angle targets using PD torque control.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from go2_stride.assets import default_go2_scene_path
from go2_stride.robot import (
    GO2_DEFAULT_KD_NMS_PER_RAD,
    GO2_DEFAULT_KP_NM_PER_RAD,
    GO2_JOINT_NAMES,
    GO2_STANDING_BASE_POS_M,
    GO2_STANDING_BASE_QUAT_WXYZ,
    GO2_STANDING_JOINT_POS_RAD,
)


@dataclass(frozen=True)
class StepTelemetry:
    """Snapshot of MuJoCo state after applying joint targets and stepping."""

    sim_time_s: float
    base_pos_m: np.ndarray
    base_quat_wxyz: np.ndarray
    base_linear_vel_world_m_s: np.ndarray
    base_angular_vel_rad_s: np.ndarray
    joint_pos_rad: dict[str, float]
    joint_vel_rad_s: dict[str, float]
    actuator_ctrl_nm: np.ndarray
    is_finite: bool


@dataclass(frozen=True)
class ObstacleContact:
    """First contact of the Go2 with a named piece of generated terrain."""

    sim_time_s: float
    obstacle_geom: str
    robot_body: str
    robot_geom_id: int
    robot_geom: str | None


class Go2MuJoCoSim:
    """Headless MuJoCo wrapper for Unitree Go2 with name-based joint control."""

    def __init__(
        self, scene_path: str | Path | None = None, *, track_obstacle_contact: bool = False
    ) -> None:
        self.scene_path = Path(scene_path) if scene_path is not None else default_go2_scene_path()
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)

        self._base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        if self._base_body_id < 0 or self.model.body_jntnum[self._base_body_id] != 1:
            raise ValueError("Expected the Go2 base body to have one free joint")
        base_joint = self.model.body_jntadr[self._base_body_id]
        if self.model.jnt_type[base_joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Expected the Go2 base body to have one free joint")
        pos_start = self.model.jnt_qposadr[base_joint]
        vel_start = self.model.jnt_dofadr[base_joint]
        self._base_position = slice(pos_start, pos_start + 3)
        self._base_quaternion = slice(pos_start + 3, pos_start + 7)
        self._base_linear_velocity = slice(vel_start, vel_start + 3)
        self._base_angular_velocity = slice(vel_start + 3, vel_start + 6)

        self.first_obstacle_contact: ObstacleContact | None = None
        self._obstacle_geoms = {}
        if track_obstacle_contact:
            self._obstacle_geoms = {
                geom_id: self.model.geom(geom_id).name
                for geom_id in range(self.model.ngeom)
                if self.model.geom_bodyid[geom_id] == 0
                and (self.model.geom(geom_id).name or "").startswith("stride_")
            }
        self._contact_probe = mujoco.MjData(self.model) if self._obstacle_geoms else None

        self.joint_name_to_id: dict[str, int] = {}
        self.joint_name_to_qpos_adr: dict[str, int] = {}
        self.joint_name_to_qvel_adr: dict[str, int] = {}
        self.joint_name_to_actuator_id: dict[str, int] = {}
        self.actuator_joint_names: tuple[str, ...] = self._build_name_mappings()

        self._actuator_qpos_adr = np.array(
            [self.joint_name_to_qpos_adr[name] for name in self.actuator_joint_names],
            dtype=np.int64,
        )
        self._actuator_qvel_adr = np.array(
            [self.joint_name_to_qvel_adr[name] for name in self.actuator_joint_names],
            dtype=np.int64,
        )

    def _build_name_mappings(self) -> tuple[str, ...]:
        actuator_joint_names: list[str] = []
        for actuator_id in range(self.model.nu):
            trntype = self.model.actuator_trntype[actuator_id]
            if trntype != mujoco.mjtTrn.mjTRN_JOINT:
                raise ValueError(
                    f"Actuator {actuator_id} has unsupported transmission type {trntype}; "
                    "expected mjTRN_JOINT."
                )
            joint_id = int(self.model.actuator_trnid[actuator_id, 0])
            joint_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            if not joint_name:
                raise ValueError(
                    f"Joint {joint_id} controlled by actuator {actuator_id} is unnamed"
                )
            if joint_name in self.joint_name_to_actuator_id:
                raise ValueError(f"Duplicate actuator mapping for joint '{joint_name}'")

            self.joint_name_to_id[joint_name] = joint_id
            self.joint_name_to_qpos_adr[joint_name] = int(self.model.jnt_qposadr[joint_id])
            self.joint_name_to_qvel_adr[joint_name] = int(self.model.jnt_dofadr[joint_id])
            self.joint_name_to_actuator_id[joint_name] = actuator_id
            actuator_joint_names.append(joint_name)

        expected = set(GO2_JOINT_NAMES)
        found = set(actuator_joint_names)
        if found != expected:
            missing = sorted(expected - found)
            extra = sorted(found - expected)
            raise ValueError(
                f"Model actuated joints do not match Unitree Go2 specification. "
                f"Missing: {missing}, extra: {extra}"
            )
        return tuple(actuator_joint_names)

    @property
    def dt_s(self) -> float:
        """Physics integration timestep in seconds."""
        return float(self.model.opt.timestep)

    def set_base_planar_force(self, force_n: float, *, axis: str) -> None:
        """Set a force along a world horizontal axis at the base center of mass."""
        self.data.xfrc_applied[self._base_body_id, :2] = (
            (force_n, 0.0) if axis == "x" else (0.0, force_n)
        )

    def last_obstacle_far_x_m(self) -> float:
        """Return the far edge of the generated blocks or stair treads."""
        edges = [
            float(self.data.geom_xpos[geom_id, 0] + abs(world_x) @ self.model.geom_size[geom_id])
            for geom_id, world_x in enumerate(self.data.geom_xmat[:, :3])
            if self.model.geom_bodyid[geom_id] == 0
            and self.model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_BOX
            and (self.model.geom(geom_id).name or "").startswith(
                ("stride_obstacle_", "stride_step_")
            )
        ]
        if not edges:
            raise ValueError(
                "Clearance requires at least one generated obstacle box or stair tread"
            )
        return max(edges)

    def reset_to_standing(
        self,
        joint_targets_rad: Mapping[str, float] | None = None,
        base_pos_m: tuple[float, float, float] = GO2_STANDING_BASE_POS_M,
        base_quat_wxyz: tuple[float, float, float, float] = GO2_STANDING_BASE_QUAT_WXYZ,
    ) -> StepTelemetry:
        """Reset MuJoCo state to a standing posture using joint names."""
        targets = GO2_STANDING_JOINT_POS_RAD if joint_targets_rad is None else joint_targets_rad
        target_vec = self.map_joint_targets_to_actuators(targets)

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._base_position] = base_pos_m
        self.data.qpos[self._base_quaternion] = base_quat_wxyz
        self.data.qpos[self._actuator_qpos_adr] = target_vec
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.first_obstacle_contact = None
        if self._contact_probe is not None:
            self._record_obstacle_contact(self.data)
        return self.read_telemetry()

    def _record_obstacle_contact(self, data: mujoco.MjData) -> None:
        for contact in data.contact:
            obstacle_id, robot_id = map(int, contact.geom)
            if contact.dist > 0 or min(obstacle_id, robot_id) < 0:
                continue
            if robot_id in self._obstacle_geoms:
                obstacle_id, robot_id = robot_id, obstacle_id
            obstacle_name = self._obstacle_geoms.get(obstacle_id)
            robot_body = self.model.geom_bodyid[robot_id]
            if obstacle_name is None or self.model.body_rootid[robot_body] != self._base_body_id:
                continue
            self.first_obstacle_contact = ObstacleContact(
                sim_time_s=float(data.time),
                obstacle_geom=obstacle_name,
                robot_body=self.model.body(int(robot_body)).name,
                robot_geom_id=robot_id,
                robot_geom=self.model.geom(robot_id).name or None,
            )
            return

    def _probe_obstacle_contact(self, probe: mujoco.MjData) -> None:
        # Recompute contacts at the integrated pose without touching the controller's data.
        probe.time = self.data.time
        probe.qpos[:] = self.data.qpos
        probe.mocap_pos[:] = self.data.mocap_pos
        probe.mocap_quat[:] = self.data.mocap_quat
        probe.eq_active[:] = self.data.eq_active
        mujoco.mj_fwdPosition(self.model, probe)
        self._record_obstacle_contact(probe)

    def base_has_external_contact(self) -> bool:
        """Check for contact between the torso and objects outside the robot."""
        return self.base_external_contact() is not None

    def base_external_contact(self) -> tuple[int, int, float] | None:
        """Return the torso geom, external geom and signed distance in metres."""
        # mj_step integrates qpos after computing contacts for the previous pose.
        mujoco.mj_fwdPosition(self.model, self.data)
        for contact in self.data.contact:
            first, second = map(int, contact.geom)
            if contact.dist > 0 or min(first, second) < 0:
                continue
            body_a, body_b = self.model.geom_bodyid[[first, second]]
            if body_b == self._base_body_id:
                first, second = second, first
                body_a, body_b = body_b, body_a
            if body_a == self._base_body_id and self.model.body_rootid[body_b] != body_a:
                return first, second, float(contact.dist)
        return None

    def map_joint_targets_to_actuators(self, joint_targets_rad: Mapping[str, float]) -> np.ndarray:
        """Map a {joint_name: target_angle_rad} dictionary into actuator index order."""
        provided = set(joint_targets_rad.keys())
        expected = set(self.actuator_joint_names)
        if provided != expected:
            missing = sorted(expected - provided)
            extra = sorted(provided - expected)
            raise ValueError(
                f"Joint targets must match actuated Go2 joints exactly. "
                f"Missing: {missing}, extra: {extra}"
            )

        targets = np.empty(self.model.nu, dtype=np.float64)
        for joint_name, target_rad in joint_targets_rad.items():
            actuator_id = self.joint_name_to_actuator_id[joint_name]
            targets[actuator_id] = float(target_rad)
        return targets

    def compute_pd_torques_nm(
        self,
        joint_targets_rad: Mapping[str, float],
        kp_nm_per_rad: float = GO2_DEFAULT_KP_NM_PER_RAD,
        kd_nms_per_rad: float = GO2_DEFAULT_KD_NMS_PER_RAD,
    ) -> np.ndarray:
        """Compute clipped actuator torques (N*m) in actuator order from joint-angle targets."""
        q_target_rad = self.map_joint_targets_to_actuators(joint_targets_rad)
        q_current_rad = self.data.qpos[self._actuator_qpos_adr]
        qd_current_rad_s = self.data.qvel[self._actuator_qvel_adr]

        torques_nm = (
            kp_nm_per_rad * (q_target_rad - q_current_rad) - kd_nms_per_rad * qd_current_rad_s
        )
        ctrl_low = self.model.actuator_ctrlrange[:, 0]
        ctrl_high = self.model.actuator_ctrlrange[:, 1]
        return np.clip(torques_nm, ctrl_low, ctrl_high)

    def step_joint_targets(
        self,
        joint_targets_rad: Mapping[str, float],
        n_substeps: int = 1,
        kp_nm_per_rad: float = GO2_DEFAULT_KP_NM_PER_RAD,
        kd_nms_per_rad: float = GO2_DEFAULT_KD_NMS_PER_RAD,
    ) -> StepTelemetry:
        """Apply PD control for the given joint targets and advance MuJoCo by ``n_substeps``."""
        if n_substeps < 1:
            raise ValueError(f"n_substeps must be >= 1, got {n_substeps}")

        for _ in range(n_substeps):
            self.data.ctrl[:] = self.compute_pd_torques_nm(
                joint_targets_rad,
                kp_nm_per_rad=kp_nm_per_rad,
                kd_nms_per_rad=kd_nms_per_rad,
            )
            mujoco.mj_step(self.model, self.data)
            if self._contact_probe is not None and self.first_obstacle_contact is None:
                self._probe_obstacle_contact(self._contact_probe)
        return self.read_telemetry()

    def is_state_finite(self) -> bool:
        """Return True iff qpos, qvel, qacc, and ctrl contain only finite values."""
        return bool(
            np.all(np.isfinite(self.data.qpos))
            and np.all(np.isfinite(self.data.qvel))
            and np.all(np.isfinite(self.data.qacc))
            and np.all(np.isfinite(self.data.ctrl))
        )

    def read_telemetry(self) -> StepTelemetry:
        """Read current robot state in named, unit-explicit fields."""
        joint_pos_rad = {
            name: float(self.data.qpos[self.joint_name_to_qpos_adr[name]])
            for name in self.actuator_joint_names
        }
        joint_vel_rad_s = {
            name: float(self.data.qvel[self.joint_name_to_qvel_adr[name]])
            for name in self.actuator_joint_names
        }
        return StepTelemetry(
            sim_time_s=float(self.data.time),
            base_pos_m=self.data.qpos[self._base_position].copy(),
            base_quat_wxyz=self.data.qpos[self._base_quaternion].copy(),
            base_linear_vel_world_m_s=self.data.qvel[self._base_linear_velocity].copy(),
            base_angular_vel_rad_s=self.data.qvel[self._base_angular_velocity].copy(),
            joint_pos_rad=joint_pos_rad,
            joint_vel_rad_s=joint_vel_rad_s,
            actuator_ctrl_nm=self.data.ctrl.copy(),
            is_finite=self.is_state_finite(),
        )


def run_standing_smoke(
    steps: int = 200,
    substeps: int = 1,
    kp_nm_per_rad: float = GO2_DEFAULT_KP_NM_PER_RAD,
    kd_nms_per_rad: float = GO2_DEFAULT_KD_NMS_PER_RAD,
    scene_path: str | Path | None = None,
) -> StepTelemetry:
    """Run headless standing verification for ``steps`` control iterations."""
    sim = Go2MuJoCoSim(scene_path=scene_path)
    telemetry = sim.reset_to_standing(GO2_STANDING_JOINT_POS_RAD)
    if not telemetry.is_finite:
        raise RuntimeError("Non-finite simulation state immediately after reset")

    for step_idx in range(steps):
        telemetry = sim.step_joint_targets(
            GO2_STANDING_JOINT_POS_RAD,
            n_substeps=substeps,
            kp_nm_per_rad=kp_nm_per_rad,
            kd_nms_per_rad=kd_nms_per_rad,
        )
        if not telemetry.is_finite:
            raise RuntimeError(f"Non-finite simulation state encountered at step {step_idx + 1}")
    return telemetry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run headless Unitree Go2 MuJoCo standing smoke check."
    )
    parser.add_argument("--steps", type=int, default=200, help="Control steps to simulate.")
    parser.add_argument("--substeps", type=int, default=1, help="MuJoCo substeps per control step.")
    parser.add_argument(
        "--kp",
        type=float,
        default=GO2_DEFAULT_KP_NM_PER_RAD,
        help="Joint proportional gain (N*m/rad).",
    )
    parser.add_argument(
        "--kd",
        type=float,
        default=GO2_DEFAULT_KD_NMS_PER_RAD,
        help="Joint derivative gain (N*m*s/rad).",
    )
    parser.add_argument(
        "--scene",
        type=Path,
        default=None,
        help="Optional path to a custom Go2 MuJoCo scene.xml.",
    )
    args = parser.parse_args(argv)

    sim = Go2MuJoCoSim(scene_path=args.scene)
    sim.reset_to_standing(GO2_STANDING_JOINT_POS_RAD)
    telemetry = sim.read_telemetry()
    for step_idx in range(args.steps):
        telemetry = sim.step_joint_targets(
            GO2_STANDING_JOINT_POS_RAD,
            n_substeps=args.substeps,
            kp_nm_per_rad=args.kp,
            kd_nms_per_rad=args.kd,
        )
        if not telemetry.is_finite:
            raise RuntimeError(f"Non-finite state at step {step_idx + 1}")

    max_joint_err_rad = max(
        abs(telemetry.joint_pos_rad[name] - GO2_STANDING_JOINT_POS_RAD[name])
        for name in GO2_JOINT_NAMES
    )
    bx, by, bz = telemetry.base_pos_m
    print(f"scene={sim.scene_path}")
    print(f"steps={args.steps} substeps={args.substeps} sim_time_s={telemetry.sim_time_s:.3f}")
    print(f"base_pos_m=({bx:.4f}, {by:.4f}, {bz:.4f})")
    print(f"max_joint_tracking_error_rad={max_joint_err_rad:.4f}")
    print(f"finite={telemetry.is_finite}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
