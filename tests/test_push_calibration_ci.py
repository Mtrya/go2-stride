"""One-off replay using the released walking checkpoint."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from go2_stride.mujoco.eval import main as evaluate

CHECKPOINT = Path(__file__).with_name("push_calibration_fixture") / "policy-0200.pt"


def test_walk_push_replay(tmp_path, capsys):
    sequence = tmp_path / "commands.json"
    sequence.write_text(
        json.dumps(
            [
                dict(duration_s=duration, vx_m_s=forward, vy_m_s=0, wz_rad_s=0)
                for duration, forward in ((1.0, 0), (6.0, 0.5), (1.0, 0))
            ]
        )
    )
    for name, force in (("control", None), ("push", "25"), ("zero", "0")):
        args = [
            str(CHECKPOINT),
            "--schedule",
            str(sequence),
            "--metrics-out",
            str(tmp_path / f"{name}.json"),
            "--trajectory-out",
            str(tmp_path / f"{name}.csv"),
        ]
        if force is not None:
            args.extend(("--lateral-push", "3.0", "0.2", force))
        assert evaluate(args) == 0

    def score(name):
        output = subprocess.check_output(
            [
                sys.executable,
                "tools/score_lateral_push.py",
                "--control-metrics",
                str(tmp_path / "control.json"),
                "--control-trajectory",
                str(tmp_path / "control.csv"),
                "--disturbed-metrics",
                str(tmp_path / f"{name}.json"),
                "--disturbed-trajectory",
                str(tmp_path / f"{name}.csv"),
            ],
            text=True,
        )
        return json.loads(output)

    pushed, zero = score("push"), score("zero")
    assert not pushed["control_fell"] and not pushed["disturbed_fell"]
    assert pushed["pre_push_samples"] == 150
    assert pushed["during_push_samples"] == 10
    assert pushed["pre_push_peak_abs_delta_vy_m_s"] == 0
    assert pushed["control_push_window_peak_abs_vy_m_s"] == pytest.approx(0.104, abs=0.001)
    assert pushed["disturbed_push_window_peak_abs_vy_m_s"] == pytest.approx(0.282, abs=0.001)
    assert zero["peak_abs_delta_world_y_m"] == 0
    assert zero["push_window_peak_abs_delta_vy_m_s"] == 0
    assert zero["recovery_time_s"] == pytest.approx(0.02)
    with capsys.disabled():
        print("GO2_LATERAL_SCORE", json.dumps({"pushed": pushed, "zero": zero}))
