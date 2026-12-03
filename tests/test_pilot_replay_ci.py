"""One-time CI replay for the independent review of the flat-ground pilot."""

import base64
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import tarfile
from pathlib import Path

import mujoco
import pytest
import torch

RELEASE_COMMIT = "f7a1c4d6be584604724d82f6c68813625b5616f4"
FIXTURES = Path(__file__).with_name("pilot_replay_fixtures")
WEIGHTS = {
    "baseline": "44af47bc508442f4ec513c3f12b804c99d499bc8b680044c26860f26f5ec9924",
    "progress": "e4124f49a1209fb0a6cd3e93e446223d52a83b0bd0002bb387ce547ae56f7244",
    "wider": "78b1d0a1f644c188271f85ff0629865f93067123d4c6283dbd1c399865f387d7",
}


def _release_source(tmp_path):
    subprocess.run(
        ["git", "fetch", "--depth=1", "origin", "tag", "flat-ground-pilot"], check=True
    )
    release = subprocess.check_output(
        ["git", "rev-parse", "flat-ground-pilot^{commit}"], text=True
    ).strip()
    assert release == RELEASE_COMMIT
    archive = tmp_path / "release-source.tar"
    subprocess.run(
        ["git", "archive", "--format=tar", "-o", str(archive), release, "src"], check=True
    )
    checkout = tmp_path / "release"
    with tarfile.open(archive) as source:
        source.extractall(checkout, filter="data")
    return checkout / "src"


def _replay(source_path, weight, output, *, export_feet):
    metrics = output.with_suffix(".json")
    speed = output.with_suffix(".csv")
    cmd = [
        sys.executable,
        "-m",
        "go2_stride.eval_mujoco",
        str(weight),
        "--metrics-out",
        str(metrics),
        "--trajectory-out",
        str(speed),
    ]
    feet = output.with_name(output.name + "-feet.csv")
    if export_feet:
        cmd.extend(("--foot-trajectory-out", str(feet)))
    subprocess.run(
        cmd,
        env=os.environ | {"PYTHONPATH": str(source_path), "OMP_NUM_THREADS": "1"},
        check=True,
    )
    result = {"metrics": json.loads(metrics.read_text()), "speed": speed.read_text()}
    if export_feet:
        result["feet"] = feet.read_text()
    assert result["metrics"]["completed_steps"] == 500
    assert result["metrics"]["finite"]
    return result


@pytest.mark.skipif(os.environ.get("GITHUB_ACTIONS") != "true", reason="Uses repository CI")
def test_flat_ground_pilot_replay(tmp_path, capsys):
    release_src = _release_source(tmp_path)
    current_src = Path(__file__).resolve().parents[1] / "src"
    result = {
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "mujoco": mujoco.__version__,
            "torch": torch.__version__,
            "release_commit": RELEASE_COMMIT,
            "ci_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
        "runs": {},
    }
    for name, expected_digest in WEIGHTS.items():
        weight = FIXTURES / f"{name}.pt"
        assert hashlib.sha256(weight.read_bytes()).hexdigest() == expected_digest
        result["runs"][name] = {
            "release": _replay(
                release_src, weight, tmp_path / f"{name}-release", export_feet=False
            ),
            "current": _replay(current_src, weight, tmp_path / f"{name}-current", export_feet=True),
        }
    encoded = base64.b64encode(gzip.compress(json.dumps(result).encode())).decode()
    with capsys.disabled():
        for offset in range(0, len(encoded), 1024):
            print(f"GO2_PILOT_CHUNK {offset} {encoded[offset : offset + 1024]}", flush=True)
        print(f"GO2_PILOT_COMPLETE {len(encoded)}", flush=True)
