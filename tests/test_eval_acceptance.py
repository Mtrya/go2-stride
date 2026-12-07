import csv
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

from go2_stride.interface import ControlConfig
from go2_stride.rl.policy import ActorCritic, save_policy


def test_standing_and_missing_capabilities_are_independently_scored(tmp_path):
    policy = ActorCritic()
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            parameter.zero_()
    checkpoint = tmp_path / "standing.pt"
    save_policy(checkpoint, policy, ControlConfig())
    output = tmp_path / "acceptance"
    script = Path(__file__).resolve().parents[1] / "tools" / "eval_acceptance.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            str(checkpoint),
            str(output),
            "--no-video",
            "--case",
            "stand",
            "--case",
            "running-stop",
            "--case",
            "height",
        ],
        check=True,
    )
    results = json.loads((output / "summary.json").read_text())["results"]
    stand = results["stand"]
    assert stand["passed"]
    assert stand["phases"][0]["metrics"]["four_feet_contact_fraction"] == 1.0
    with (output / "stand" / "feet.csv").open() as stream:
        feet = list(csv.DictReader(stream))
    assert len(feet) == 400
    assert all(row["clearance_m"] for row in feet)

    assert results["running-stop"]["reasons"] == ["forward_command_limit"]
    assert results["height"]["reasons"] == ["base_height_command_unavailable"]
    assert results["running-stop"]["rollout"] is None
    assert results["height"]["rollout"] is None


def test_ramp_platform_case_extends_the_landing_and_stays_supplementary(tmp_path):
    policy = ActorCritic()
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            parameter.zero_()
    checkpoint = tmp_path / "standing.pt"
    save_policy(checkpoint, policy, ControlConfig())
    output = tmp_path / "acceptance"
    script = Path(__file__).resolve().parents[1] / "tools" / "eval_acceptance.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            str(checkpoint),
            str(output),
            "--no-video",
            "--case",
            "ramp",
            "--case",
            "ramp-platform",
        ],
        check=True,
    )
    report = json.loads((output / "summary.json").read_text())
    assert report["acceptance"] == {"passed": 0, "total": 1}  # The extended case stays outside.
    assert report["groups"]["terrain"] == {"passed": 0, "total": 1}
    assert report["groups"]["supplementary"] == {"passed": 0, "total": 1}

    def platform_half_length(scene):
        geoms = ET.parse(scene / "scene.xml").getroot().iter("geom")
        platform = next(geom for geom in geoms if geom.get("name") == "stride_ramp_platform")
        return float(platform.get("size").split()[0])

    assert platform_half_length(output / "scenes" / "ramp") == 1.0
    assert platform_half_length(output / "scenes" / "ramp-platform") == 2.0
    assert (output / "scenes" / "ramp" / "terrain.json") != (
        output / "scenes" / "ramp-platform" / "terrain.json"
    )
    assert report["results"]["ramp"]["scenario"]["parameters"]["ramp_platform_m"] == 2.0
    extended = report["results"]["ramp-platform"]
    assert extended["scenario"]["parameters"]["ramp_platform_m"] == 4.0
    assert extended["protocol"]["scene_overrides"] == {"ramp_platform_m": 4.0}
    assert extended["protocol"]["supplementary"] is True
    # Same route gate: only the landing platform moves.
    assert extended["scenario"]["route_goal_x_m"] == report["results"]["ramp"]["scenario"][
        "route_goal_x_m"
    ]
