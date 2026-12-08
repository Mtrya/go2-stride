import csv
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "compare_pre_contact.py"
LEGS = ("FL", "FR", "RL", "RR")


def _write_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def _run_comparison(tmp_path):
    output = tmp_path / "comparison.csv"
    metrics = tmp_path / "obstacle.json"
    args = ["--obstacle-metrics", str(metrics), "--output", str(output)]
    for label in ("obstacle", "control"):
        args.extend(
            (
                f"--{label}-trajectory",
                str(tmp_path / f"{label}-speed.csv"),
                f"--{label}-feet",
                str(tmp_path / f"{label}-feet.csv"),
            )
        )
    result = subprocess.run(
        [sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False
    )
    return result, output


def _compare(tmp_path, *, contact_s=0.04, bad_command=False, missing_foot=False):
    contact = (
        None if contact_s is None else {"sim_time_s": contact_s, "obstacle_geom": "stride_step_0"}
    )
    metrics = tmp_path / "obstacle.json"
    metrics.write_text(json.dumps({"first_obstacle_contact": contact}))
    for label in ("obstacle", "control"):
        speed = tmp_path / f"{label}-speed.csv"
        feet = tmp_path / f"{label}-feet.csv"
        times = (0.02, 0.04000000000000001, 0.06) if label == "control" else (0.02, 0.04, 0.06)
        _write_csv(
            speed,
            ("sim_time_s", "cmd_vx_m_s", "cmd_vy_m_s", "cmd_wz_rad_s"),
            [
                (time, 0.25 if bad_command and label == "control" and index == 1 else 0.5, 0, 0)
                for index, time in enumerate(times)
            ],
        )
        _write_csv(
            feet,
            ("sim_time_s", "foot", "center_x_m", "center_y_m", "center_z_m"),
            [
                (time, leg, 0.375 if label == "obstacle" else 0.25, 0, 0.125)
                for index, time in enumerate(times)
                for leg in LEGS
                if not (missing_foot and label == "control" and index == 0 and leg == "FR")
            ],
        )
    return _run_comparison(tmp_path)


def test_compares_only_foot_samples_before_contact(tmp_path):
    result, output = _compare(tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["paired_foot_samples"] == 4
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["foot"] for row in rows] == list(LEGS)
    assert {float(row["sim_time_s"]) for row in rows} == {0.02}
    assert {float(row["delta_x_m"]) for row in rows} == {0.125}
    assert {float(row["delta_z_m"]) for row in rows} == {0.0}


def test_contact_before_first_foot_sample_writes_empty_comparison(tmp_path):
    result, output = _compare(tmp_path, contact_s=0.006)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["paired_foot_samples"] == 0
    with output.open(newline="") as stream:
        assert list(csv.DictReader(stream)) == []


@pytest.mark.parametrize(
    ("changes", "message"),
    (
        ({"bad_command": True}, "velocity commands differ"),
        ({"missing_foot": True}, "expected one sample for each foot"),
        ({"contact_s": None}, "no obstacle contact was observed"),
        ({"contact_s": 0.08}, "velocity trace ends before first contact"),
    ),
)
def test_rejects_incomplete_or_unmatched_runs(tmp_path, changes, message):
    result, output = _compare(tmp_path, **changes)
    assert result.returncode == 2, result.stderr
    assert message in result.stderr
    assert not output.exists()


@pytest.mark.parametrize(
    ("control_heights", "error"),
    (
        (("0.27", "0.27", "0.16"), None),
        (("0.27", "0.16", "0.27"), "base height commands differ at 0.04 s"),
        (("0.27", "", "0.27"), "base height commands differ at 0.04 s"),
        (("0.27", "nan", "0.27"), "expected finite numbers for cmd_base_height_m"),
    ),
)
def test_compares_height_through_the_interval_containing_contact(tmp_path, control_heights, error):
    result, output = _compare(tmp_path)
    assert result.returncode == 0, result.stderr
    output.unlink()
    for label, heights in (("obstacle", ("0.27",) * 3), ("control", control_heights)):
        path = tmp_path / f"{label}-speed.csv"
        with path.open(newline="") as stream:
            header, *rows = csv.reader(stream)
        _write_csv(
            path,
            (*header, "cmd_base_height_m"),
            [(*row, height) for row, height in zip(rows, heights, strict=True)],
        )
    result, output = _run_comparison(tmp_path)
    if error is None:
        assert result.returncode == 0, result.stderr
        assert output.exists()
    else:
        assert result.returncode == 2, result.stderr
        assert error in result.stderr
        assert not output.exists()


def test_compares_two_mujoco_exports_before_first_contact(tmp_path):
    import torch

    from go2_stride.interface import ControlConfig
    from go2_stride.mujoco.eval import main
    from go2_stride.mujoco.sim import Go2MuJoCoSim
    from go2_stride.mujoco.terrain import generate_terrain
    from go2_stride.rl.policy import ActorCritic, save_policy

    control = generate_terrain(tmp_path / "control", "flat")
    sim = Go2MuJoCoSim(control)
    sim.reset_to_standing()
    foot = sim.model.geom("FL")
    x, y, z = sim.data.geom_xpos[foot.id]
    scene = ET.parse(control)
    world = scene.getroot().find("worldbody")
    world.find("geom[@name='floor']").set("pos", "0 0 -1")
    scene.write(control, encoding="unicode")
    # A 3.6 mm gap delays initial contact until after the first 20 ms sample.
    ET.SubElement(
        world,
        "geom",
        name="stride_step_0",
        type="box",
        pos=f"{x} {y} {z - foot.size[0] - 0.0036 - 0.005}",
        size="0.01 0.01 0.005",
    )
    obstacle = control.with_name("with-step.xml")
    scene.write(obstacle, encoding="unicode")

    policy = ActorCritic()
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            parameter.zero_()
    checkpoint = tmp_path / "standing.pt"
    save_policy(checkpoint, policy, ControlConfig())
    schedule = tmp_path / "schedule.json"
    schedule.write_text(json.dumps([{"duration_s": 0.1, "vx_m_s": 0, "vy_m_s": 0, "wz_rad_s": 0}]))
    for label, path in (("obstacle", obstacle), ("control", control)):
        assert (
            main(
                [
                    str(checkpoint),
                    "--scene",
                    str(path),
                    "--schedule",
                    str(schedule),
                    "--track-obstacle-contact",
                    "--metrics-out",
                    str(tmp_path / f"{label}.json"),
                    "--trajectory-out",
                    str(tmp_path / f"{label}-speed.csv"),
                    "--foot-trajectory-out",
                    str(tmp_path / f"{label}-feet.csv"),
                ]
            )
            == 0
        )

    result, output = _run_comparison(tmp_path)
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert 0.02 < summary["first_obstacle_contact"]["sim_time_s"] < 0.04
    assert summary["paired_foot_samples"] == 4
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    for row in rows:
        for axis in "xyz":
            assert float(row[f"delta_{axis}_m"]) == pytest.approx(0, abs=1e-12)
