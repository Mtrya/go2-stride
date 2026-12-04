"""Verify the two update scopes and keep the raw simulation traces."""

import base64
import json
import shutil
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("terrain_backward_fit_fixture")
DIGESTS = {
    "source": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "flat-three": "d62a8d56d26344c8f11c9621291900014fbabe104545fa46ca3e2d04f71caff9",
}


def omit_meshes(info):
    return None if info.isdir() and Path(info.name).name == "assets" else info


def read(path):
    return json.loads(path.read_text())


def test_terrain_backward_fit(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        assert sha256((FIXTURE / f"{name}.pt").read_bytes()).hexdigest() == digest
    output = tmp_path / "terrain-backward-fit"
    with capsys.disabled():
        subprocess.run(
            [sys.executable, str(FIXTURE / "run.py"), str(FIXTURE), str(output)],
            check=True,
            timeout=900,
        )
        config = read(output / "config.json")
        qualifications = read(output / "demonstrations" / "eligibility.json")
        assert len(qualifications) == 3 and all(
            row["target"]["pass"] for row in qualifications.values()
        )
        assert config["rows"]["backward"] == 900 and config["rows"]["preserve"] > 2000
        assert (output / "labels.pt").is_file()
        summary = read(output / "summary.json")
        expected = {"source"} | {
            f"{arm}-policy-{step:04d}" for arm in ("full", "last-layer") for step in (100, 250, 500)
        }
        assert set(summary) == expected
        for name, metrics in summary.items():
            if name != "source":
                assert len(metrics["updated_parameters"]) == (8 if name.startswith("full-") else 2)
            terrain = read(output / "terrain" / name / "summary.json")
            assert terrain["split"] == "development" and terrain["seed"] == 103
            assert (
                len(terrain["scenes"]) == len(read(output / "flat" / name / "summary.json")) == 10
            )
            assert len(read(output / "settling" / name / "summary.json")) == 8
            assert len(read(output / "movement" / name / "summary.json")) == 3
        for name in ("run.py", "evaluate.py"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}.pt\n" for name, digest in DIGESTS.items())
        )
        artifact = tmp_path / "terrain-backward-fit.tar.gz"
        with tarfile.open(artifact, "w:gz") as archive:
            archive.add(output, arcname=output.name, filter=omit_meshes)
        stream = base64.b64encode(artifact.read_bytes()).decode()
        for offset in range(0, len(stream), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {stream[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(stream)}")
