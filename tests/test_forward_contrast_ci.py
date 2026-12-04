"""Run the matched encoding experiment in the repository's Linux environment."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("forward_contrast_fixture")
DIGEST = "81b8e5816ee45b6b7a145f3ebcc40dd3ed7a696d68cfdf6eb1df839909763d2b"


def test_matched_forward_contrast(tmp_path, capsys):
    assert sha256((FIXTURE / "window-source.pt").read_bytes()).hexdigest() == DIGEST
    output = tmp_path / "forward-height-contrast"
    with capsys.disabled():
        subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "--extra",
                "genesis",
                "pytest",
                "-q",
                "tests/test_forward_height.py",
            ],
            check=True,
            timeout=480,
        )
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
            timeout=1000,
        )
        summary = json.loads((output / "summary.json").read_text())
        assert list(summary) == ["contrast-1", "contrast-4"]
        for label, data in summary.items():
            final = json.loads((output / label / "training.jsonl").read_text().splitlines()[-1])
            assert final["transitions"] == 38_400
            assert list(data) == ["obstacles-0", "obstacles-longer"]
        for file in FIXTURE.glob("*.py"):
            shutil.copyfile(file, output / file.name)
        shutil.copyfile(FIXTURE / "height.toml", output / "height.toml")
        (output / "source-sha256.txt").write_text(f"{DIGEST}  window-source.pt\n")
        archive = tmp_path / "forward-height-contrast.tar.gz"
        with tarfile.open(archive, "w:gz") as bundle:
            bundle.add(
                output,
                arcname=output.name,
                filter=lambda item: (
                    None if item.name.startswith(f"{output.name}/generated") else item
                ),
            )
        payload = base64.b64encode(archive.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
