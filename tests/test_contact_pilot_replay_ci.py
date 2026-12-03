"""One-time replay of the published proprioceptive control on stairs and flat ground."""

import base64
import csv
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import mujoco
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
WEIGHT = Path(__file__).with_name("contact_pilot_fixture") / "policy-0100.pt"
WEIGHT_SHA = "75bf7d9f38680dfe3a8ebe2c6a9a7f4542f0d0dc300e73fbb18caa3664ef3a88"


def _read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.skipif(os.environ.get("GITHUB_ACTIONS") != "true", reason="Uses repository CI")
def test_published_proprioceptive_policy_contact_control(tmp_path, capsys):
    assert hashlib.sha256(WEIGHT.read_bytes()).hexdigest() == WEIGHT_SHA
    schedule = tmp_path / "schedule.json"
    schedule.write_text(
        json.dumps(
            [
                {"duration_s": duration, "vx_m_s": speed, "vy_m_s": 0, "wz_rad_s": 0}
                for duration, speed in ((0.6, 0), (6.4, 0.5), (1.0, 0))
            ]
        )
    )
    parameters = tmp_path / "parameters.json"
    parameters.write_text(
        json.dumps({"ramp_angle_deg": 2.0, "stair_rise_m": 0.012, "obstacle_height_m": 0.012})
    )
    for kind in ("stairs", "flat"):
        scene = tmp_path / kind
        subprocess.run(
            [
                "go2-mujoco-terrain",
                kind,
                str(scene),
                "--seed",
                "8589934598",
                "--parameters",
                str(parameters),
            ],
            check=True,
        )
        subprocess.run(
            [
                "go2-mujoco-eval",
                str(WEIGHT),
                "--terrain-dir",
                str(scene),
                "--schedule",
                str(schedule),
                "--track-obstacle-contact",
                "--metrics-out",
                str(tmp_path / f"{kind}.json"),
                "--trajectory-out",
                str(tmp_path / f"{kind}-speed.csv"),
                "--foot-trajectory-out",
                str(tmp_path / f"{kind}-feet.csv"),
            ],
            env=os.environ | {"OMP_NUM_THREADS": "1"},
            check=True,
        )
    comparison = tmp_path / "comparison.csv"
    compare = subprocess.check_output(
        [
            sys.executable,
            str(ROOT / "tools" / "compare_pre_contact.py"),
            "--obstacle-metrics",
            str(tmp_path / "stairs.json"),
            "--obstacle-trajectory",
            str(tmp_path / "stairs-speed.csv"),
            "--obstacle-feet",
            str(tmp_path / "stairs-feet.csv"),
            "--control-trajectory",
            str(tmp_path / "flat-speed.csv"),
            "--control-feet",
            str(tmp_path / "flat-feet.csv"),
            "--output",
            str(comparison),
        ],
        text=True,
    )
    summary = json.loads(compare)
    del summary["output"]
    paired = _read_csv(comparison)
    assert paired
    summary["maximum_pre_contact_abs_difference_m"] = [
        max(abs(float(row[f"delta_{axis}_m"])) for row in paired) for axis in "xyz"
    ]
    summary["last_pre_contact_sample_s"] = float(paired[-1]["sim_time_s"])
    fields = ("center_x_m", "center_y_m", "center_z_m")
    obstacle_feet = _read_csv(tmp_path / "stairs-feet.csv")
    flat_feet = _read_csv(tmp_path / "flat-feet.csv")
    summary["first_difference_over_1e_minus_12_m"] = None
    for obstacle, flat in zip(obstacle_feet, flat_feet, strict=True):
        assert (obstacle["sim_time_s"], obstacle["foot"]) == (flat["sim_time_s"], flat["foot"])
        difference = [float(obstacle[key]) - float(flat[key]) for key in fields]
        if any(abs(value) > 1e-12 for value in difference):
            summary["first_difference_over_1e_minus_12_m"] = {
                "sim_time_s": float(obstacle["sim_time_s"]),
                "foot": obstacle["foot"],
                "difference_xyz_m": difference,
            }
            break
    evidence = {
        "runtime": {
            "python": platform.python_version(),
            "mujoco": mujoco.__version__,
            "torch": torch.__version__,
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
        "summary": summary,
        "comparison.csv": comparison.read_text(),
        "stairs.json": json.loads((tmp_path / "stairs.json").read_text()),
        "flat.json": json.loads((tmp_path / "flat.json").read_text()),
    }
    encoded = base64.b64encode(gzip.compress(json.dumps(evidence).encode())).decode()
    with capsys.disabled():
        for offset in range(0, len(encoded), 1024):
            print(f"GO2_PILOT_CHUNK {offset} {encoded[offset : offset + 1024]}", flush=True)
        print(f"GO2_PILOT_COMPLETE {len(encoded)}", flush=True)
