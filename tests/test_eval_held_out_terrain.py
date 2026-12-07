"""Regression tests for tools/eval_held_out_terrain.py (#172).

Guarantees the held-out evaluator never sneaks development parameters into
the reserved split, covers all four terrain families, and keeps the same
verdict semantics as tools/eval_terrain_candidate.py.
"""

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "tools" / "eval_held_out_terrain.py"


def load():
    spec = importlib.util.spec_from_file_location("eval_held_out_terrain", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


review = load()


def test_scenes_cover_all_four_terrain_families():
    assert set(review.SCENES) == {"flat", "ramp", "stairs", "obstacles"}
    for kind, overrides in review.SCENES.values():
        assert kind in {"flat", "ramp", "stairs", "obstacles"}
        assert overrides == {}, "held-out dimensions must not be overridden"


def test_no_held_out_or_development_dimension_literals_in_scenes():
    # The evaluator must take dimensions only from TERRAIN_SETS["held-out"].
    held_out = {10, 10.0, 0.05, 0.26, 0.06, 0.48, 1619}
    development = {8, 8.0, 0.045, 0.24, 0.055, 0.45, 103}
    for _kind, overrides in review.SCENES.values():
        for value in overrides.values():
            assert value not in held_out | development


def test_split_and_seed_come_from_terrain_sets():
    params, seed = review.TERRAIN_SETS["held-out"]
    assert seed == 1619
    assert params.ramp_angle_deg == 10
    assert params.stair_rise_m == 0.05
    assert params.stair_tread_m == 0.26
    assert params.obstacle_height_m == 0.06
    assert params.obstacle_spacing_m == 0.48


def test_verdict_matches_development_evaluator():
    dev = importlib.util.spec_from_file_location(
        "eval_terrain_candidate", REPO / "tools" / "eval_terrain_candidate.py"
    )
    dev_module = importlib.util.module_from_spec(dev)
    sys.modules[dev.name] = dev_module
    dev.loader.exec_module(dev_module)
    cases = [
        {"route_completed": True, "fell": False},
        {"route_completed": True, "fell": True},
        {"route_completed": False, "fell": False},
        {
            "route_completed": True,
            "fell": False,
            "obstacle_clearance": {"first_all_feet_clear_s": 6.2},
        },
        {
            "route_completed": True,
            "fell": False,
            "obstacle_clearance": {"first_all_feet_clear_s": None},
        },
    ]
    for case in cases:
        assert review.verdict(case) == dev_module.verdict(case), case
