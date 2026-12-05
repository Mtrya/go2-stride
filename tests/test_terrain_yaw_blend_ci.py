"""Verify and archive the continuous yaw action-blend experiment."""

import base64
import json
import shutil
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("terrain_yaw_blend_fixture")
DIGESTS = {
    "terrain.pt": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "reverse.pt": "7b12c87a471d511b3bdc0a388d254ae54aba779e9d5e5c5be78e13de1e54f592",
    "turn-right.pt": "2a49f1ea4604a5112df303b4e1d40ff06b08aed0fddb6cecbac5cfd7f6a0e349",
    "turn-left.pt": "d5465892242955cbb15cbd933238070a3bca8ec4417cb1fc90f18767cf6dc167",
}


def test_terrain_yaw_blend(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        assert sha256((FIXTURE / name).read_bytes()).hexdigest() == digest, name
    command = [sys.executable, str(FIXTURE / "run.py"), str(FIXTURE)]
    smoke = tmp_path / "smoke"
    output = tmp_path / "terrain-yaw-blend"
    with capsys.disabled():
        subprocess.run([*command, str(smoke), "--smoke"], check=True, timeout=120)
        smoke_report = json.loads((smoke / "summary.json").read_text())
        assert len(smoke_report["wide"]) == 3
        for variant in ("narrow", "wide"):
            assert (
                smoke_report[variant]["pure-standing-right-040"]["segments"][1]["max_yaw_weight"]
                > 0.999
            )
            assert (
                smoke_report[variant]["combined-slow-forward"]["segments"][1]["max_yaw_weight"] > 0
            )
        print("GO2_TERRAIN_YAW_BLEND smoke OK; full comparison started", flush=True)
        subprocess.run([*command, str(output)], check=True, timeout=720)
        report = json.loads((output / "summary.json").read_text())
        assert set(report) == {"base", "narrow", "wide"}
        for variant, cases in report.items():
            assert cases.keys() == report["base"].keys()
            assert len(cases) == 36
            for name, outcome in cases.items():
                for suffix in (".csv", "-feet.csv", "-actions.csv"):
                    assert (output / variant / f"{name}{suffix}").is_file()
                if name.startswith("terrain-"):
                    assert "terrain" in outcome
        shutil.copyfile(FIXTURE / "run.py", output / "run.py")
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in DIGESTS.items())
        )
        artifact = tmp_path / "terrain-yaw-blend.tar.gz"
        with tarfile.open(artifact, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        payload = base64.b64encode(artifact.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
