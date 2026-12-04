"""Run and retain a paired stop-tracking pilot on the private Linux runner."""

import base64
import json
import os
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("stop_tracking_fixture")
DIGEST = "2a717a3e1526f176ec32a8d3e641509c861692206259643fe007d0f9141af4fa"


def test_matched_stop_tracking(tmp_path, capsys):
    assert sha256((FIXTURE / "policy-0020.pt").read_bytes()).hexdigest() == DIGEST
    output = tmp_path / "scaled-flat-stop-tracking"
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
                str(FIXTURE),
                str(output),
            ],
            check=True,
            timeout=1600,
            env=os.environ | {"MUJOCO_GL": "egl", "LIBGL_ALWAYS_SOFTWARE": "1"},
        )
        configs = []
        for arm, scale in (("control", None), ("stop-025", 0.025)):
            rows = [
                json.loads(line)
                for line in (output / arm / "training.jsonl").read_text().splitlines()
            ]
            assert len(rows) == 30 and rows[-1]["transitions"] == 46_080
            assert sum(row["command_step_counts"]["stop"] for row in rows) > 0
            config = json.loads((output / arm / "config.json").read_text())
            assert config["environment"].pop("stop_linear_error_scale") == scale
            configs.append(config)
        assert configs[0] == configs[1]
        assert len(json.loads((output / "summary.json").read_text())) == 7
        shutil.copyfile(FIXTURE / "run.py", output / "run.py")
        shutil.copyfile(FIXTURE / "slip-05.toml", output / "slip-05.toml")
        (output / "source-sha256.txt").write_text(f"{DIGEST}  policy-0020.pt\n")
        archive_path = tmp_path / "scaled-flat-stop-tracking.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
