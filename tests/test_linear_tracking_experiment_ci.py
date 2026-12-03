"""Run the matched flat-ground training experiment on Linux CI."""

import base64
import json
import shutil
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("linear_tracking_fixture")
SOURCE_DIGEST = "09b2363095c80cdd1f943492ab5710872495121f7649bb4de13c291af3762bd8"


def test_linear_tracking_scale_pilot(tmp_path, capsys):
    source = FIXTURE / "forward.pt"
    assert sha256(source.read_bytes()).hexdigest() == SOURCE_DIGEST
    output = tmp_path / "linear-tracking-pilot"
    output.mkdir()
    training_config = Path("configs/flat-ground-motion-band.toml").read_text()
    replay_cases = [f"warm-start={source}"]
    for arm, scale in (("control", 0.25), ("narrow", 0.16)):
        config = output / f"{arm}.toml"
        config.write_text(
            training_config.replace(
                "[environment]", f"[environment]\ntracking_linear_error_scale = {scale}"
            )
            + "\n[training]\ncheckpoint_every = 50\n"
        )
        run = output / arm
        with capsys.disabled():
            print(f"Running {arm}: {scale}", flush=True)
            subprocess.run(
                [
                    "uv",
                    "run",
                    "--locked",
                    "--extra",
                    "genesis",
                    "go2-genesis-train",
                    "--device",
                    "cpu",
                    "--seed",
                    "1",
                    "--num-envs",
                    "64",
                    "--rollout-steps",
                    "24",
                    "--iterations",
                    "200",
                    "--config",
                    str(config),
                    "--init-policy",
                    str(source),
                    "--output",
                    str(run),
                ],
                check=True,
            )
        resolved = json.loads((run / "config.json").read_text())
        assert resolved["environment"]["tracking_linear_error_scale"] == scale
        history = (run / "training.jsonl").read_text().splitlines()
        assert len(history) == 200
        assert json.loads(history[-1])["transitions"] == 307200
        for iteration in (50, 100, 150, 200):
            replay_cases.append(f"{arm}-{iteration:04d}={run / f'policy-{iteration:04d}.pt'}")
    for file in ("replay.py", "report.py"):
        shutil.copyfile(FIXTURE / file, output / file)
    (output / "source-sha256.txt").write_text(f"{SOURCE_DIGEST}  forward.pt\n")
    with capsys.disabled():
        subprocess.run(
            [sys.executable, str(output / "replay.py"), str(output), *replay_cases],
            check=True,
        )
        subprocess.run([sys.executable, str(output / "report.py"), str(output)], check=True)
    archive = tmp_path / "linear-tracking-pilot.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=6) as stream:
        stream.add(output, arcname=output.name)
    payload = base64.b64encode(archive.read_bytes()).decode()
    with capsys.disabled():
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
