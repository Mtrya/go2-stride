"""Confirm the two-simulator replay on the private Linux CI runner."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

import pytest

FIXTURE = Path(__file__).with_name("scaled_replay_fixture")
DIGESTS = {
    100: "5938922055dde89ac8fa900f6f83ab31653dd3030a8c0797d6c7c0703bb478e8",
    150: "55f29be8ae04bdc3fcfa1a3f3689e312473fb532fa79da498667e205a73c16e2",
    200: "b90b1a9be4cf881e856ab6d6f90ee9d8c8479e5e60223b860f20ebcb7268d8a8",
}


def test_scaled_replay(tmp_path, capsys):
    for step, digest in DIGESTS.items():
        path = FIXTURE / f"policy-{step:04d}.pt"
        assert sha256(path.read_bytes()).hexdigest() == digest
    output = tmp_path / "scaled-flat-simulator-replay"
    with capsys.disabled():
        subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "--extra",
                "genesis",
                "python",
                str(FIXTURE / "replay.py"),
                str(FIXTURE),
                str(output),
            ],
            check=True,
            timeout=650,
        )
        summary = json.loads((output / "summary.json").read_text())
        for checkpoint in summary.values():
            assert checkpoint["initial_observation_max_difference"] < 1e-6
            for simulator in ("genesis", "mujoco"):
                assert checkpoint[simulator]["nominal"]["end_s"] == pytest.approx(8)
                assert checkpoint[simulator]["nominal"]["failure"] is None
        assert summary["policy-0200"]["mujoco"]["zero"]["end_s"] == pytest.approx(0.22)
        assert summary["policy-0200"]["mujoco"]["zero"]["failure"] == "torso"
        for result in summary["policy-0200"]["fixed_targets"].values():
            assert result["shared_ticks"] >= 5
            assert result["max_target_difference_rad"] < 1e-6

        shutil.copyfile(FIXTURE / "replay.py", output / "replay.py")
        (output / "source-sha256.json").write_text(json.dumps(DIGESTS, indent=2) + "\n")
        archive = tmp_path / "scaled-flat-simulator-replay.tar.gz"
        with tarfile.open(archive, "w:gz") as bundle:
            bundle.add(output, arcname=output.name)
        payload = base64.b64encode(archive.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
