"""Gate the matched Genesis runs on reproduction of the published baseline."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from math import isclose
from pathlib import Path

FIXTURE = Path(__file__).with_name("stair_finish_fixture")
CONFIG = Path("configs/rough-terrain-balanced-commands.toml")
SOURCE_DIGEST = "905fb30e3d54d19b11977a431b18b70c7faaba803840145823c389e29e477f21"
PRIMARY_CASE = "platform-far-034"


def run_clearance(source, destination, clearance_m):
    subprocess.run(
        [
            "uv",
            "run",
            "--locked",
            "--extra",
            "genesis",
            "python",
            str(FIXTURE / "measure.py"),
            str(source),
            str(CONFIG),
            str(destination),
            str(clearance_m),
        ],
        check=True,
        timeout=480,
    )
    summary = json.loads((destination / "summary.json").read_text())
    assert len(summary["cases"]) == 6
    assert all(case["end_condition"] for case in summary["cases"])
    return summary


def check_baseline(summary):
    case = next(
        case
        for case in summary["cases"]
        if case["spawn"] == "platform-far" and case["target_vx_m_s"] == 0.34
    )
    assert case["end_condition"] == "extended_finish"
    assert isclose(case["end_time_s"], 2.10, abs_tol=0.06)
    support = case["first_lower_support_s"]
    assert all(support[foot] is not None for foot in ("FL", "FR"))
    assert all(support[foot] is None for foot in ("RL", "RR"))
    assert all(case["first_foot_beyond_platform_s"][foot] is not None for foot in ("RL", "RR"))


def primary_trace_delta(baseline, extended):
    first = json.loads((baseline / f"{PRIMARY_CASE}.json").read_text())
    second = json.loads((extended / f"{PRIMARY_CASE}.json").read_text())
    assert len(second) >= len(first)
    max_position_delta_m = 0.0
    for control, treatment in zip(first, second, strict=False):
        assert control["time_s"] == treatment["time_s"]
        assert control["target_vx_m_s"] == treatment["target_vx_m_s"]
        control_positions = [control["base_m"], *control["feet_m"]]
        treatment_positions = [treatment["base_m"], *treatment["feet_m"]]
        for a, b in zip(control_positions, treatment_positions, strict=True):
            max_position_delta_m = max(
                max_position_delta_m,
                *(abs(x - y) for x, y in zip(a, b, strict=True)),
            )
    assert max_position_delta_m <= 0.0001
    return {
        "common_samples_including_initial": len(first),
        "max_position_delta_m": max_position_delta_m,
        "additional_control_steps": len(second) - len(first),
    }


def export_archive(tmp_path, output):
    archive = tmp_path / "stair-landing-finish.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=6) as stream:
        stream.add(output, arcname=output.name)
    payload = base64.b64encode(archive.read_bytes()).decode()
    for offset in range(0, len(payload), 8192):
        print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
    print(f"GO2_HISTORY_COMPLETE {len(payload)}")


def test_stair_landing_finish_comparison(tmp_path, capsys):
    source = FIXTURE / "policy-0150.pt"
    assert sha256(source.read_bytes()).hexdigest() == SOURCE_DIGEST
    output = tmp_path / "stair-landing-finish"
    output.mkdir()
    baseline = output / "clearance-045"
    extended = output / "clearance-075"
    shutil.copyfile(FIXTURE / "measure.py", output / "measure.py")
    shutil.copyfile(CONFIG, output / CONFIG.name)
    (output / "source-sha256.txt").write_text(f"{SOURCE_DIGEST}  policy-0150.pt\n")
    with capsys.disabled():
        try:
            reference = run_clearance(source, baseline, 0.45)
            check_baseline(reference)
            print("GO2_STAIR_BASELINE_VERIFIED; starting 0.75 m comparison", flush=True)
            treatment = run_clearance(source, extended, 0.75)
            assert reference["environment"] == treatment["environment"]
            assert reference["control"] == treatment["control"]
            assert reference["seed"] == treatment["seed"]
            assert (reference["terrain"] | {"stair_exit_clearance_m": 0.75}) == treatment["terrain"]
            delta = primary_trace_delta(baseline, extended)
            (output / "pair-validation.json").write_text(json.dumps(delta, indent=2) + "\n")
        finally:
            export_archive(tmp_path, output)
