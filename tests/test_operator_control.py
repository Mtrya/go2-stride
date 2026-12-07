"""Regression tests for tools/score_operator_control.py.

The scorer is a pure-CSV/JSON reader; these tests build synthetic rollouts so
each verdict (aligned / opposed / stalled / released / post-fall exclusion) is
checked without running a simulation.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "score_operator_control.py"
spec = importlib.util.spec_from_file_location("score_operator_control", SCRIPT)
assert spec and spec.loader
scorer = importlib.util.module_from_spec(spec)
# dataclasses resolves annotations through sys.modules; register first.
sys.modules[spec.name] = scorer
spec.loader.exec_module(scorer)

FIELDS = [
    "sim_time_s",
    "cmd_vx_m_s",
    "cmd_vy_m_s",
    "cmd_wz_rad_s",
    "meas_vx_m_s",
    "meas_vy_m_s",
    "meas_wz_rad_s",
    "base_x_m",
    "base_y_m",
    "base_z_m",
    "proj_gravity_z",
]


def _row(t, cmd, meas, x=0.0, y=0.0, up=-1.0):
    return {
        "sim_time_s": f"{t:.2f}",
        "cmd_vx_m_s": f"{cmd[0]}",
        "cmd_vy_m_s": f"{cmd[1]}",
        "cmd_wz_rad_s": f"{cmd[2]}",
        "meas_vx_m_s": f"{meas[0]}",
        "meas_vy_m_s": f"{meas[1]}",
        "meas_wz_rad_s": f"{meas[2]}",
        "base_x_m": f"{x:.4f}",
        "base_y_m": f"{y:.4f}",
        "base_z_m": "0.30",
        "proj_gravity_z": f"{up}",
    }


def _write(
    directory: Path,
    name: str,
    rows: list[dict],
    *,
    fell=False,
    survival=None,
    route=True,
    scene="flat",
    protocol="regular",
) -> tuple[Path, Path]:
    metrics = directory / f"{name}.json"
    trajectory = directory / f"{name}.csv"
    payload = {
        "fell": fell,
        "survival_time_s": survival if survival is not None else len(rows) * 0.02,
        "total_steps": len(rows),
        "completed_steps": len(rows),
        "finite": True,
        "route_completed": route,
        "vx_rmse_m_s": 0.01,
        "scenario": {"terrain": scene, "protocol": protocol},
    }
    metrics.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with trajectory.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return metrics, trajectory


def _rows(segments):
    """segments: list of (command, measured, frames, x_travel)."""
    rows, t, x = [], 0.02, 0.0
    for cmd, meas, frames, travel in segments:
        for i in range(frames):
            x += travel / frames
            rows.append(_row(t, cmd, meas, x=x))
            t = round(t + 0.02, 2)
    return rows


def test_aligned_command_is_recognized(tmp_path):
    rows = _rows(
        [
            ((0, 0, 0), (0, 0, 0), 30, 0.0),
            ((1.0, 0, 0), (0.7, 0, 0), 100, 1.4),
            ((0, 0, 0), (0, 0, 0), 50, 0.0),
        ]
    )
    m, c = _write(tmp_path, "run", rows)
    result = scorer.score_run("aligned", m, c)
    seg = result.segments[1]
    assert seg.verdict == "aligned"
    assert seg.axes[0].verdict == "aligned"
    assert seg.axes[0].agree_fraction == 1.0
    assert result.max_command_pre_fall["verdict"] == "aligned"
    assert result.max_command_pre_fall["base_x_travel_m"] > 0
    assert result.release["settled"] is True


def test_sustained_opposite_command_is_flagged(tmp_path):
    rows = _rows(
        [
            ((0, 0, 0), (0, 0, 0), 30, 0.0),
            ((1.0, 0, 0), (-0.6, 0, 0), 100, -1.2),
            ((0, 0, 0), (0, 0, 0), 50, 0.0),
        ]
    )
    m, c = _write(tmp_path, "run", rows)
    result = scorer.score_run("opposed", m, c)
    assert result.segments[1].verdict == "opposed"
    assert result.segments[1].axes[0].verdict == "opposed"
    assert result.max_command_pre_fall["verdict"] == "opposed"


def test_zero_motion_is_stalled_not_aligned(tmp_path):
    rows = _rows(
        [
            ((0, 0, 0), (0, 0, 0), 30, 0.0),
            ((1.0, 0.5, 1.5), (0, 0, 0), 150, 0.0),
            ((0, 0, 0), (0, 0, 0), 40, 0.0),
        ]
    )
    m, c = _write(tmp_path, "run", rows, scene="stairs")
    result = scorer.score_run("stalled", m, c)
    assert result.segments[1].verdict == "stalled"
    assert result.scene == "stairs"


def test_post_fall_frames_are_excluded_from_intent(tmp_path):
    # Before the fall the robot follows the command; after the fall it drifts
    # backwards. Only the pre-fall frames may contribute to the verdict.
    rows = _rows(
        [
            ((0, 0, 0), (0, 0, 0), 20, 0.0),
            ((1.0, 0, 0), (0.7, 0, 0), 60, 0.84),
        ]
    )
    # Append post-fall frames with reversed measured velocity.
    t = round(20 * 0.02 + 60 * 0.02 + 0.02, 2)
    for i in range(60):
        rows.append(_row(round(t + i * 0.02, 2), (1.0, 0, 0), (-0.9, 0, 0), x=0.84))
    m, c = _write(tmp_path, "run", rows, fell=True, survival=1.62)
    result = scorer.score_run("fall", m, c)
    seg = result.segments[1]
    assert seg.verdict == "aligned"
    assert seg.frames_pre_fall < seg.frames_total
    assert seg.frames_valid > 0
    # All post-fall frames were excluded from the scored window.
    assert seg.frames_valid <= seg.frames_pre_fall


def test_short_window_is_insufficient(tmp_path):
    rows = _rows(
        [
            ((0, 0, 0), (0, 0, 0), 30, 0.0),
            ((1.0, 0.5, 1.5), (0.5, 0.2, 0.3), 12, 0.1),
            ((0, 0, 0), (0, 0, 0), 40, 0.0),
        ]
    )
    m, c = _write(tmp_path, "run", rows, fell=True, survival=0.92)
    result = scorer.score_run("short", m, c)
    assert result.segments[1].verdict == "insufficient"


def test_cli_writes_report_for_multiple_runs(tmp_path):
    rows = _rows(
        [
            ((0, 0, 0), (0, 0, 0), 30, 0.0),
            ((1.0, 0, 0), (0.7, 0, 0), 80, 1.1),
            ((0, 0, 0), (0, 0, 0), 40, 0.0),
        ]
    )
    m1, c1 = _write(tmp_path, "a", rows, protocol="regular")
    m2, c2 = _write(tmp_path, "b", rows, protocol="extreme", scene="obstacles")
    out = tmp_path / "report.json"
    assert (
        scorer.main(
            [
                "--run",
                f"a={m1}|{c1}",
                "--run",
                f"b={m2}|{c2}",
                "--output",
                str(out),
            ]
        )
        == 0
    )
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report["runs"]) == {"a", "b"}
    assert report["runs"]["b"]["scene"] == "obstacles"
    assert "interpretation_limits" in report


def test_run_parser_rejects_bad_spec():
    with pytest.raises(Exception):
        scorer._parse_run("no-separator")
