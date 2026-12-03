"""One-time evidence capture for the published flat walking checkpoint."""

import base64
import gzip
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
WEIGHT = Path(__file__).with_name("axis_probe_fixture") / "policy-0200.pt"
SHA256 = "21bfb6907ee2648da1e648cba7e119a5ca0e667096d4ceea660f27dda5c13e69"
EXPECTED_COMMANDS = {
    "forward": (0.5, 0, 0),
    "backward": (-0.5, 0, 0),
    "left": (0, 0.25, 0),
    "right": (0, -0.25, 0),
    "turn-left": (0, 0, 0.75),
    "turn-right": (0, 0, -0.75),
}


@pytest.mark.skipif(os.environ.get("GITHUB_ACTIONS") != "true", reason="Uses repository CI")
def test_published_flat_walking_policy_single_axis_probe(tmp_path, capsys):
    output = tmp_path / "axes"
    subprocess.run(
        [sys.executable, str(ROOT / "tools" / "probe_flat_axes.py"), str(WEIGHT), str(output)],
        env=os.environ | {"OMP_NUM_THREADS": "1"},
        check=True,
    )
    report = json.loads((output / "summary.json").read_text())
    assert report["checkpoint_sha256"] == SHA256
    assert report["expected_late_motion_samples"] == 75
    assert set(report["cases"]) == set(EXPECTED_COMMANDS)
    for name, command in EXPECTED_COMMANDS.items():
        assert tuple(report["cases"][name]["command"].values()) == command
    evidence = {
        "runtime": {
            "python": platform.python_version(),
            "mujoco": mujoco.__version__,
            "torch": torch.__version__,
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
        "report": report,
        "trajectories": {path.name: path.read_text() for path in output.glob("*.csv")},
    }
    encoded = base64.b64encode(gzip.compress(json.dumps(evidence).encode())).decode()
    with capsys.disabled():
        for offset in range(0, len(encoded), 1024):
            print(f"GO2_PILOT_CHUNK {offset} {encoded[offset : offset + 1024]}", flush=True)
        print(f"GO2_PILOT_COMPLETE {len(encoded)}", flush=True)
