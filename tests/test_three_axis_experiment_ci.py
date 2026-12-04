"""Run the three-axis pilot on the private Linux runner and retain its evidence."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("three_axis_fixture")
DIGEST = "4e2a4a97db9749599bbdabdbf032ad31b4b99a8f7323c69b969759a31b5c1e41"


def test_three_axis_from_scratch(tmp_path, capsys):
    reference = FIXTURE / "policy-0030.pt"
    assert sha256(reference.read_bytes()).hexdigest() == DIGEST
    output = tmp_path / "scaled-flat-three-axis"
    with capsys.disabled():
        subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "--extra",
                "genesis",
                "python",
                str(FIXTURE / "run.py"),
                str(reference),
                str(output),
            ],
            check=True,
            timeout=3000,
        )
        training = output / "training"
        rows = [json.loads(line) for line in (training / "training.jsonl").read_text().splitlines()]
        assert len(rows) == 300 and rows[-1]["transitions"] == 921_600
        expected_modes = {
            "stop",
            "forward",
            "backward",
            "left",
            "right",
            "turn_left",
            "turn_right",
            "combined",
        }
        assert set(rows[-1]["command_step_counts"]) == expected_modes
        assert all(
            sum(row["command_step_counts"][mode] for row in rows) > 0 for mode in expected_modes
        )
        config = json.loads((training / "config.json").read_text())
        assert "initial_checkpoint" not in config
        assert config["environment"]["foot_slip"] == 0.5
        assert config["environment"]["stop_linear_error_scale"] == 0.025
        summary = json.loads((output / "summary.json").read_text())
        assert set(summary) == {"policy-0100", "policy-0200", "policy-0300"}
        for name in summary:
            cases = json.loads((output / "replay" / name / "summary.json").read_text())
            assert len(cases) == 10
        shutil.copyfile(FIXTURE / "run.py", output / "run.py")
        (output / "source-sha256.txt").write_text(f"{DIGEST}  policy-0030.pt\n")
        archive_path = tmp_path / "scaled-flat-three-axis.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
