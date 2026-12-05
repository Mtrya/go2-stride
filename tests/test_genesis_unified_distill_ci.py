"""Check Genesis training, regular checkpoints and MuJoCo replay before archiving."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("genesis_unified_distill_fixture")
DIGESTS = {
    "terrain.pt": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "reverse.pt": "7b12c87a471d511b3bdc0a388d254ae54aba779e9d5e5c5be78e13de1e54f592",
    "turn-right.pt": "2a49f1ea4604a5112df303b4e1d40ff06b08aed0fddb6cecbac5cfd7f6a0e349",
    "turn-left.pt": "d5465892242955cbb15cbd933238070a3bca8ec4417cb1fc90f18767cf6dc167",
}


def test_genesis_unified_distill(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        assert sha256((FIXTURE / name).read_bytes()).hexdigest() == digest, name
    command = [
        "uv",
        "run",
        "--locked",
        "--extra",
        "genesis",
        "python",
        str(FIXTURE / "run.py"),
        str(FIXTURE),
    ]
    smoke, output = tmp_path / "smoke", tmp_path / "genesis-unified-distill"
    with capsys.disabled():
        subprocess.run([*command, str(smoke), "--smoke"], check=True, timeout=480)
        data = json.loads((smoke / "summary.json").read_text())
        assert len(data) == 5 and all(len(replays) == 3 for replays in data.values())
        print("GO2_GENESIS_UNIFIED smoke OK; full comparison started", flush=True)
        subprocess.run([*command, str(output)], check=True, timeout=1800)
        report = json.loads((output / "summary.json").read_text())
        assert set(report) == {"teacher", "fixed-2", "fixed-4", "student-2", "student-4"}
        assert all(len(replays) == 41 for replays in report.values())
        training = output / "training"
        for arm, drivers in (
            ("fixed", ["teacher"] * 4),
            ("student", ["teacher", "student", "student", "student"]),
        ):
            log = json.loads((training / f"{arm}.json").read_text())
            assert [row["driver"] for row in log] == drivers
            assert all(sum(row["samples_by_terrain"]) > 0 for row in log)
            assert all(row["teacher_batch_max_delta"] <= 2e-5 for row in log)
            for index in range(1, 5):
                assert (training / f"{arm}-{index}.pt").is_file()
        for name in ("run.py", "yaw_replay.py"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in DIGESTS.items())
        )
        artifact = tmp_path / "genesis-unified-distill.tar.gz"
        with tarfile.open(artifact, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(artifact.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
