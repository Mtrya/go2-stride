"""Run the matched foot-slip pilot on the private Linux runner."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("foot_slip_fixture")
DIGEST = "a5398b1dccd0798fd8621a0e96240b2d414d3bb26521462e1307947df7704d10"


def test_matched_foot_slip(tmp_path, capsys):
    assert sha256((FIXTURE / "policy-0200.pt").read_bytes()).hexdigest() == DIGEST
    output = tmp_path / "scaled-flat-foot-slip"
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
        for arm in ("slip-0", "slip-05"):
            rows = (output / arm / "training.jsonl").read_text().splitlines()
            assert len(rows) == 60 and json.loads(rows[-1])["transitions"] == 92_160
        shutil.copyfile(FIXTURE / "run.py", output / "run.py")
        shutil.copyfile(FIXTURE / "switching.toml", output / "switching.toml")
        (output / "source-sha256.txt").write_text(f"{DIGEST}  policy-0200.pt\n")
        archive_path = tmp_path / "scaled-flat-foot-slip.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
