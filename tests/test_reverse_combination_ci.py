"""Run a smoke gate and archive the fixed reverse-combination comparison."""

import base64
import csv
import json
import shutil
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("reverse_combination_fixture")
DIGESTS = {
    "terrain.pt": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "reverse.pt": "7b12c87a471d511b3bdc0a388d254ae54aba779e9d5e5c5be78e13de1e54f592",
    "turn-right.pt": "2a49f1ea4604a5112df303b4e1d40ff06b08aed0fddb6cecbac5cfd7f6a0e349",
    "turn-left.pt": "d5465892242955cbb15cbd933238070a3bca8ec4417cb1fc90f18767cf6dc167",
    "flat-three.pt": "d62a8d56d26344c8f11c9621291900014fbabe104545fa46ca3e2d04f71caff9",
}


def test_reverse_combination(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        assert sha256((FIXTURE / name).read_bytes()).hexdigest() == digest, name
    command = [sys.executable, str(FIXTURE / "run.py"), str(FIXTURE)]
    smoke = tmp_path / "smoke"
    output = tmp_path / "reverse-combination"
    with capsys.disabled():
        subprocess.run([*command, str(smoke), "--smoke"], check=True, timeout=120)
        for name, expected in (("base", 0.0), ("gain-030", 0.74), ("gain-015", 1.0)):
            with (smoke / name / "combined-low-backward-weights.csv").open(newline="") as file:
                weights = [
                    float(row["effective_combination_weight"]) for row in csv.DictReader(file)
                ]
            assert abs(max(weights) - expected) < 0.002, (name, max(weights))
        print("GO2_REVERSE_COMBINATION smoke OK; full comparison started", flush=True)
        subprocess.run([*command, str(output)], check=True, timeout=720)
        report = json.loads((output / "summary.json").read_text())
        for variant, cases in report.items():
            assert len(cases) == 45
            assert cases.keys() == report["base"].keys()
            for name in cases:
                assert (output / variant / f"{name}-weights.csv").is_file()
        for name in ("run.py", "yaw_replay.py"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in DIGESTS.items())
        )
        artifact = tmp_path / "reverse-combination.tar.gz"
        with tarfile.open(artifact, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(artifact.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
