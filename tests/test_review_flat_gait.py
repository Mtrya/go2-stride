"""Keep the independent gait replay aligned with the gated flat-PPO scorer."""

import importlib.util
from pathlib import Path

from go2_stride.mujoco.eval import CommandSegment

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "review_flat_gait.py"
spec = importlib.util.spec_from_file_location("review_flat_gait", SCRIPT)
assert spec and spec.loader
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def test_routes_match_the_six_gated_flat_cases():
    assert set(review.ROUTES) == {
        "forward",
        "backward",
        "left",
        "right",
        "restart",
        "change-direction",
    }
    assert [segment.vx_m_s for segment in review.ROUTES["forward"]] == [0.0, 0.5, 0.0]
    assert [segment.vy_m_s for segment in review.ROUTES["right"]] == [0.0, -0.25, 0.0]
    assert [segment.vy_m_s for segment in review.ROUTES["left"]] == [0.0, 0.25, 0.0]
    assert len(review.ROUTES["restart"]) == 5
    assert [segment.vy_m_s for segment in review.ROUTES["change-direction"]] == [
        0.0,
        -0.25,
        0.0,
        0.25,
        0.0,
    ]
    assert all(
        isinstance(segment, CommandSegment) and segment.duration_s > 0
        for schedule in review.ROUTES.values()
        for segment in schedule
    )


def _route(passed: bool, fell: bool = False):
    return {
        "rollout": {
            "completed_steps": 400,
            "total_steps": 400,
            "survival_time_s": 8.0,
            "vx_rmse_m_s": 0.1,
            "vy_rmse_m_s": 0.02,
            "wz_rmse_rad_s": 0.1,
            "distance_xy_m": 3.8,
            "min_base_z_m": 0.25,
            "fell": fell,
        },
        "segments": [{"pass": passed, "median": [0.5, 0.0, 0.0]}],
        "pass": passed,
    }


def test_comparison_reports_match_and_mismatch():
    published = {"forward": _route(True), "right": _route(False)}
    replayed = {"forward": _route(True), "right": _route(False)}
    report = review.compare(published, replayed)
    assert report["forward"]["status"] == "match"
    assert report["forward"]["fell_match"] is True
    assert report["forward"]["max_rollout_delta"] == 0.0

    flipped = {"forward": _route(False), "right": _route(True, fell=True)}
    report = review.compare(published, flipped)
    assert report["forward"]["status"] == "verdict_mismatch"
    assert report["right"]["fell_match"] is False

    report = review.compare(published, {"forward": _route(True)})
    assert report["right"]["status"] == "missing_in_replay"
