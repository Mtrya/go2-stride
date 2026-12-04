"""Run and retain the lateral mirror pilot on the private Linux runner."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("lateral_mirror_fixture")
DIGEST = "286b793956f50713623e5123162eb19713a6ff815bfc64f3b773ea24c42b42ed"


def test_matched_lateral_mirror(tmp_path, capsys):
    assert sha256((FIXTURE / "policy-0030.pt").read_bytes()).hexdigest() == DIGEST
    output = tmp_path / "scaled-flat-lateral-mirror"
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
        )
        for arm, coefficient in (("control", 0.0), ("mirror", 0.5)):
            rows = [
                json.loads(line)
                for line in (output / arm / "training.jsonl").read_text().splitlines()
            ]
            assert len(rows) == 30 and rows[-1]["transitions"] == 46_080
            if coefficient:
                assert all(row["lateral_mirror_mse"] > 0 for row in rows)
            else:
                assert all("lateral_mirror_mse" not in row for row in rows)
            config = json.loads((output / arm / "config.json").read_text())
            assert config["ppo"]["lateral_mirror_coef"] == coefficient
        assert len(json.loads((output / "summary.json").read_text())) == 7
        shutil.copyfile(FIXTURE / "run.py", output / "run.py")
        shutil.copyfile(FIXTURE / "slip-05.toml", output / "slip-05.toml")
        (output / "source-sha256.txt").write_text(f"{DIGEST}  policy-0030.pt\n")
        archive_path = tmp_path / "scaled-flat-lateral-mirror.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
