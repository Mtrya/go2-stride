"""One-time CPU replay of the documented Genesis training and evaluation commands."""

import json
import os
import subprocess

import pytest


@pytest.mark.skipif(os.environ.get("GITHUB_ACTIONS") != "true", reason="Uses repository CI")
def test_genesis_training_and_mujoco_checkpoint_from_installed_commands(tmp_path) -> None:
    training = tmp_path / "training"
    subprocess.run(
        [
            "uv",
            "run",
            "--isolated",
            "--locked",
            "--extra",
            "genesis",
            "go2-genesis-train",
            "--device",
            "cpu",
            "--num-envs",
            "2",
            "--rollout-steps",
            "8",
            "--iterations",
            "1",
            "--seed",
            "1",
            "--output",
            str(training),
        ],
        check=True,
        timeout=480,
    )
    checkpoint = training / "policy-0001.pt"
    assert checkpoint.stat().st_size > 0
    metrics = tmp_path / "metrics.json"
    subprocess.run(
        ["go2-mujoco-eval", str(checkpoint), "--metrics-out", str(metrics)],
        check=True,
        timeout=120,
    )
    summary = json.loads(metrics.read_text())
    assert summary["finite"]
    assert summary["completed_steps"] > 0
