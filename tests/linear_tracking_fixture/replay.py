"""Replay fixed longitudinal transitions and record late response per segment."""

import csv
import json
import sys
from dataclasses import asdict
from math import hypot
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from go2_stride.mujoco import eval as evaluator
from go2_stride.mujoco.eval import (
    CommandSegment,
    evaluate_policy_in_mujoco,
    save_trajectory_csv,
)
from go2_stride.rl.policy import load_policy


class JointTraceSim(evaluator.Go2MuJoCoSim):
    """Observe the commanded and measured joint angles on the replay's physics path."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.joint_trace = []

    def step_joint_targets(self, joint_targets_rad, *args, **kwargs):
        telemetry = super().step_joint_targets(joint_targets_rad, *args, **kwargs)
        row = {"sim_time_s": telemetry.sim_time_s}
        for name, target in joint_targets_rad.items():
            row[f"{name}_target_rad"] = round(target, 7)
            row[f"{name}_measured_rad"] = round(telemetry.joint_pos_rad[name], 7)
        self.joint_trace.append(row)
        return telemetry


torch.set_num_threads(1)
root = Path(sys.argv[1])
scenarios = {
    "forward-first": ((1, 0), (3, 0.4), (2, 0), (3, -0.4), (2, 0)),
    "reverse-first": ((1, 0), (3, -0.4), (2, 0), (3, 0.4), (2, 0)),
    "direct-reversal": ((1, 0), (3, 0.4), (3, -0.4), (3, 0.4), (2, 0)),
}
(root / "schedules").mkdir(parents=True, exist_ok=True)
for name, durations in scenarios.items():
    schedule = [CommandSegment(duration, vx, 0, 0) for duration, vx in durations]
    (root / "schedules" / f"{name}.json").write_text(
        json.dumps([asdict(segment) for segment in schedule], indent=2) + "\n"
    )

for specification in sys.argv[2:]:
    label, checkpoint = specification.split("=", 1)
    output = root / "mujoco" / label
    output.mkdir(parents=True, exist_ok=True)
    policy, control = load_policy(checkpoint)
    report = {}
    for name in scenarios:
        schedule = [
            CommandSegment(**segment)
            for segment in json.loads((root / "schedules" / f"{name}.json").read_text())
        ]
        feet = []
        sims = []

        def traced_sim(*args, **kwargs):
            sim = JointTraceSim(*args, **kwargs)
            sims.append(sim)
            return sim

        with patch.object(evaluator, "Go2MuJoCoSim", traced_sim):
            summary, velocity = evaluate_policy_in_mujoco(
                policy, control, schedule=schedule, foot_samples=feet
            )
        save_trajectory_csv(output / f"{name}.csv", velocity)
        joint_rows = sims[0].joint_trace[: len(velocity)]
        assert [row["sim_time_s"] for row in joint_rows] == [row.sim_time_s for row in velocity]
        if joint_rows:
            with (output / f"{name}-joints.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(joint_rows[0]))
                writer.writeheader()
                writer.writerows(joint_rows)
        if feet:
            from go2_stride.mujoco.eval import _save_csv

            _save_csv(output / f"{name}-feet.csv", feet, type(feet[0]))
        records = []
        start = 0
        for index, segment in enumerate(schedule):
            steps = round(segment.duration_s / control.period_s)
            stop = start + steps
            late = velocity[start + steps // 2 : stop]
            start = stop
            target = segment.vx_m_s
            record = {
                "start_s": (stop - steps) * control.period_s,
                "end_s": stop * control.period_s,
                "target_vx_m_s": target,
                "late_samples": len(late),
                "expected_late_samples": (steps + 1) // 2,
                "evaluated": index != 0,
                "metrics": None,
                "passed": None,
            }
            if len(late) == record["expected_late_samples"]:
                metrics = {
                    "vx_median_m_s": median(row.meas_vx_m_s for row in late),
                    "vx_abs_error_median_m_s": median(
                        abs(row.meas_vx_m_s - target) for row in late
                    ),
                    "vy_abs_median_m_s": median(abs(row.meas_vy_m_s) for row in late),
                    "xy_speed_median_m_s": median(
                        hypot(row.meas_vx_m_s, row.meas_vy_m_s) for row in late
                    ),
                    "yaw_abs_median_rad_s": median(abs(row.meas_wz_rad_s) for row in late),
                }
                record["metrics"] = metrics
                record["passed"] = (
                    metrics["vx_abs_error_median_m_s"] <= 0.15
                    and metrics["vy_abs_median_m_s"] <= 0.10
                    and metrics["yaw_abs_median_rad_s"] <= 0.20
                    if target
                    else metrics["xy_speed_median_m_s"] <= 0.08
                    and metrics["yaw_abs_median_rad_s"] <= 0.10
                )
            records.append(record)
        report[name] = {
            "summary": asdict(summary),
            "segments": records,
            "passed": not summary.fell
            and summary.finite
            and all(record["passed"] for record in records if record["evaluated"]),
        }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
