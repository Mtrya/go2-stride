"""Run the hosted CPU pilot and retain its evidence in the private job log."""

import base64
import json
import os
import subprocess
import tarfile


def test_scaled_flat_cpu_pilot(tmp_path, capsys):
    output = tmp_path / "scaled-flat-cpu-pilot"
    with capsys.disabled():
        subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "--extra",
                "genesis",
                "python",
                "tools/run_scaled_flat_ppo.py",
                str(output),
                "--device",
                "cpu",
                "--num-envs",
                "128",
                "--iterations",
                "200",
                "--four-only",
            ],
            env=os.environ | {"MUJOCO_GL": "egl"},
            check=True,
            timeout=1500,
        )
        metrics = [
            json.loads(line)
            for line in (output / "four-training" / "training.jsonl").read_text().splitlines()
        ]
        assert metrics[-1]["transitions"] == 614_400
        command_counts = {
            label: sum(row["command_step_counts"][label] for row in metrics)
            for label in metrics[-1]["command_step_counts"]
        }
        assert all(
            command_counts[label] for label in ("forward", "backward", "left", "right", "stop")
        )
        assert not any(command_counts[label] for label in ("turn_left", "turn_right", "combined"))
        report = json.loads((output / "summary.json").read_text())
        assert list(report["four"]) == [
            f"policy-{iteration:04d}.pt" for iteration in (50, 100, 150, 200)
        ]
        assert (output / "four-replay" / "policy-0200" / "restart.mp4").stat().st_size > 0
        archive = tmp_path / "scaled-flat-cpu-pilot.tar.gz"
        with tarfile.open(archive, "w:gz") as bundle:
            bundle.add(output, arcname=output.name)
        payload = base64.b64encode(archive.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
