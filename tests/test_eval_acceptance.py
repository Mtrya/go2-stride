import csv
import json
import subprocess
import sys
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
