"""One-off replay of the team release on the Linux CI runner."""

import csv
import json
from pathlib import Path

import mujoco
import pytest
import torch

from go2_stride.mujoco.eval import main
from go2_stride.mujoco.terrain import generate_terrain

FIXTURE = Path(__file__).with_name("t4_clearance_fixture")


def test_replay_obstacles_with_and_without_stop(tmp_path):
    metadata = json.loads((FIXTURE / "terrain.json").read_text())
    terrain = tmp_path / "obstacles"
    generate_terrain(
        terrain,
        "obstacles",
        metadata["split"],
        seed=metadata["seed"],
        parameter_overrides=metadata["parameters"],
    )
    results = {}
    for name, ticks, first_route, last_foot in (
        ("cross", 400, 3.94, 1.9522439096807667),
        ("pause-crossing", 480, 4.40, 1.9492473320076817),
    ):
        metrics = tmp_path / "metrics.json"
        trajectory = tmp_path / "velocity.csv"
        feet = tmp_path / "feet.csv"
        assert main(
            [
                str(FIXTURE / "policy-0200.pt"),
                "--terrain-dir",
                str(terrain),
                "--schedule",
                str(FIXTURE / f"{name}.json"),
                "--metrics-out",
                str(metrics),
                "--trajectory-out",
                str(trajectory),
                "--foot-trajectory-out",
                str(feet),
            ]
        ) == 0
        result = json.loads(metrics.read_text())
        with trajectory.open(newline="") as stream:
            base_rows = list(csv.DictReader(stream))
        with feet.open(newline="") as stream:
            foot_rows = list(csv.DictReader(stream))
        route_time = next(
            float(row["sim_time_s"]) for row in base_rows if float(row["base_x_m"]) >= 2.25
        )
        rear_foot = float(foot_rows[-1]["center_x_m"])
        assert result["route_completed"] and not result["fell"]
        assert result["completed_steps"] == len(base_rows) == ticks
        assert route_time == pytest.approx(first_route)
        assert foot_rows[-1]["foot"] == "RR"
        assert rear_foot == pytest.approx(last_foot, abs=0.001)
        assert result["obstacle_clearance"]["last_obstacle_far_x_m"] == pytest.approx(
            2.105920482491108
        )
        assert result["obstacle_clearance"]["first_all_feet_clear_s"] is None
        results[name] = dict(
            result, first_route_s=route_time, final_right_rear_center_x_m=rear_foot
        )
    print("GO2_T4_CLEARANCE_REPLAY", json.dumps(results), mujoco.__version__, torch.__version__)
