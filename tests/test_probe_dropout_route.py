import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "eval_probe_dropout_pair.py"


@pytest.mark.parametrize(
    ("clearance_s", "cleared_in_lane"),
    [(2.0, True), (3.0, False), (4.0, False), (None, False)],
)
def test_probe_dropout_requires_goal_and_clearance_before_first_exit(clearance_s, cleared_in_lane):
    spec = importlib.util.spec_from_file_location("eval_probe_dropout_pair", SCRIPT)
    evaluation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluation)
    body = [
        SimpleNamespace(sim_time_s=1.0, base_x_m=1.0, base_y_m=0.0),
        SimpleNamespace(sim_time_s=2.0, base_x_m=1.2, base_y_m=0.2),
        SimpleNamespace(sim_time_s=3.0, base_x_m=1.2, base_y_m=0.6),
        SimpleNamespace(sim_time_s=4.0, base_x_m=1.3, base_y_m=0.0),
    ]
    verdict = evaluation.route_verdict(
        SimpleNamespace(finite=True, fell=False),
        body,
        {"route_goal_x_m": 1.0, "route_half_width_m": 0.5},
        clearance_s,
    )
    assert verdict == {
        "first_lane_exit_s": 3.0,
        "reached_goal_in_lane": True,
        "all_feet_clear_in_lane": cleared_in_lane,
        "pass": cleared_in_lane,
    }
