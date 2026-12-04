"""Run both stopping-target arms and preserve their trajectories for comparison."""

import base64
import json
import shutil
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("terrain_reverse_stop_distill_fixture")
DIGESTS = {
    "source.pt": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "full-0250.pt": "2a49f1ea4604a5112df303b4e1d40ff06b08aed0fddb6cecbac5cfd7f6a0e349",
    "full-0500.pt": "f4e6f80055cb42b25bea78d731c64be96da2b73c1cd6baed73d8deb79fd06bd9",
    "labels.pt": "4dcef48a8df80aeefad70c9e0149f479605c234293d4324042bff812e416b317",
    "student-state-labels.pt": "7615baf9ce848574c29e56355032c967460797d64c79cdb2724166b30912db13",
    "flat-35.pt": "a1e96a8b6b56549b9abc08e6dcc32e7ed382843a82622b3e087eabb893b8bd2e",
}


def omit_meshes(info):
    return None if info.isdir() and Path(info.name).name == "assets" else info


def test_terrain_reverse_stop_distill(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        actual = sha256((FIXTURE / name).read_bytes()).hexdigest()
        assert actual == digest, f"{name}: expected SHA-256 {digest}, got {actual}"
    output = tmp_path / "terrain-reverse-stop-distill"
    with capsys.disabled():
        subprocess.run(
            [sys.executable, str(FIXTURE / "run.py"), str(FIXTURE), str(output)],
            check=True,
            timeout=900,
        )
        summary = json.loads((output / "summary.json").read_text())
        config = json.loads((output / "config.json").read_text())
        assert config["reverse_stop_rows"] == 100 and config["stop_target_rmse"] > 0
        assert (output / "reverse-stop-labels.pt").is_file()
        assert len(list((output / "demonstrations").glob("*.csv"))) == 4
        assert set(summary) == {"source"} | {
            f"{arm}-policy-{step:04d}"
            for arm in ("source-stop", "teacher-stop")
            for step in (100, 250, 500)
        }
        for label in summary:
            terrain = json.loads((output / "terrain" / label / "summary.json").read_text())
            assert terrain["split"] == "development" and terrain["seed"] == 103
            for folder, count in (("flat", 10), ("settling", 8), ("movement", 3)):
                scores = json.loads((output / folder / label / "summary.json").read_text())
                assert len(scores) == count
        for name in ("run.py", "evaluate.py", "backward_fit.py", "reverse_stop.py"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in DIGESTS.items())
        )
        archive_path = tmp_path / "terrain-reverse-stop-distill.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name, filter=omit_meshes)
        payload = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
