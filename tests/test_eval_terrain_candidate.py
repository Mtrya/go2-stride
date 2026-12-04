"""Regression guards for the development-terrain candidate evaluator."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "eval_terrain_candidate.py"
spec = importlib.util.spec_from_file_location("eval_terrain_candidate", SCRIPT)
assert spec is not None and spec.loader is not None
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def test_scenes_cover_the_four_development_families():
    kinds = {kind for kind, _ in review.SCENES.values()}
    assert kinds == {"flat", "ramp", "stairs", "obstacles"}


def test_scenes_use_only_development_parameters():
    # Held-out values from go2_stride.mujoco.terrain.HELD_OUT must not appear.
    held_out = {10.0, 0.05, 0.26, 0.06, 0.48}
    for name, (_, overrides) in review.SCENES.items():
        for value in overrides.values():
            assert value not in held_out, (name, value)
    assert review.SCENES["ramp-8deg"][1]["ramp_angle_deg"] == 8.0
    assert review.SCENES["stairs-45mm"][1]["stair_rise_m"] == 0.045
    assert review.SCENES["obstacles-55mm"][1]["obstacle_height_m"] == 0.055


def test_verdict_requires_route_completion_and_no_fall():
    base = {"route_completed": True, "fell": False, "vx_rmse_m_s": 0.05}
    assert review.verdict(base)["pass"] is True
    assert review.verdict(base | {"fell": True})["pass"] is False
    assert review.verdict(base | {"route_completed": False})["pass"] is False


def test_verdict_requires_obstacle_clearance_when_tracked():
    base = {"route_completed": True, "fell": False}
    tracked = base | {"obstacle_clearance": {"first_all_feet_clear_s": 4.2}}
    assert review.verdict(tracked)["pass"] is True
    assert review.verdict(tracked)["first_all_feet_clear_s"] == 4.2
    missing = base | {"obstacle_clearance": {"first_all_feet_clear_s": None}}
    assert review.verdict(missing)["pass"] is False
