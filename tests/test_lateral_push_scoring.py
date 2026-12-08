import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from go2_stride.interface import ControlConfig
from go2_stride.mujoco.eval import main as evaluate
from go2_stride.rl.policy import ActorCritic, save_policy

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "score_lateral_push.py"


@pytest.mark.parametrize("axis", ["x", "y", None])
def test_lateral_push_scoring_checks_the_world_axis(monkeypatch, axis) -> None:
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    score = runpy.run_path(str(SCRIPT))["score"]
    control = {"total_steps": 1, "fell": False, "finite": True}
    push = {"start_s": 0.0, "duration_s": 0.02, "force_n": 25.0}
    if axis is not None:
        push["world_axis"] = axis
    disturbed = dict(control, lateral_push=push)
    samples = [(0.02, 0.0, 0.0, 0.0, 0.0, 0.0)]
    args = ((control, samples), (disturbed, samples), 0.10, 0.50)
    if axis == "x":
        with pytest.raises(ValueError, match="world y axis"):
            score(*args)
    else:
        assert score(*args)["during_push_samples"] == 1


def test_lateral_push_scoring_uses_the_matching_reference(tmp_path) -> None:
    checkpoint = tmp_path / "standing.pt"
    policy = ActorCritic()
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            parameter.zero_()
    save_policy(checkpoint, policy, ControlConfig())
    schedule = tmp_path / "schedule.json"
    schedule.write_text(json.dumps([{"duration_s": 0.6, "vx_m_s": 0, "vy_m_s": 0, "wz_rad_s": 0}]))

    for label, force in (("control", None), ("disturbed", "25"), ("zero", "0")):
        args = [
            str(checkpoint),
            "--schedule",
            str(schedule),
            "--metrics-out",
            str(tmp_path / f"{label}.json"),
            "--trajectory-out",
            str(tmp_path / f"{label}.csv"),
        ]
        if force is not None:
            args.extend(("--lateral-push", "0.2", "0.1", force))
        assert evaluate(args) == 0

    def compare(label):
        completed = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--control-metrics",
                str(tmp_path / "control.json"),
                "--control-trajectory",
                str(tmp_path / "control.csv"),
                "--disturbed-metrics",
                str(tmp_path / f"{label}.json"),
                "--disturbed-trajectory",
                str(tmp_path / f"{label}.csv"),
                "--hold-s",
                "0.10",
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        return json.loads(completed.stdout)

    pushed = compare("disturbed")
    assert pushed["pre_push_samples"] == 10
    assert pushed["during_push_samples"] == 5
    assert pushed["pre_push_peak_abs_delta_vy_m_s"] == 0
    assert pushed["pre_push_peak_abs_delta_world_y_m"] == 0
    assert pushed["push_window_peak_abs_delta_vy_m_s"] > 0.08
    assert pushed["peak_abs_delta_world_y_m"] > 0

    no_force = compare("zero")
    assert no_force["push_window_peak_abs_delta_vy_m_s"] == 0
    assert no_force["post_push_peak_abs_delta_vy_m_s"] == 0
    assert no_force["peak_abs_delta_world_y_m"] == 0
    assert no_force["recovery_time_s"] == pytest.approx(0.02)

    # A recorded fall before the hold interval completes censors the recovery.
    metrics = tmp_path / "zero.json"
    payload = json.loads(metrics.read_text())
    payload.update(fell=True, survival_time_s=0.34)
    metrics.write_text(json.dumps(payload))
    stopped = compare("zero")
    assert stopped["disturbed_fell"]
    assert stopped["recovery_time_s"] is None
