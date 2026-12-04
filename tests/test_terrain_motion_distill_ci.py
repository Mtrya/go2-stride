"""Run both fixed-Actor fits and preserve independently auditable traces."""

import base64
import json
import shutil
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("terrain_motion_distill_fixture")
DIGESTS = {
    "source": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "flat-four": "4e2a4a97db9749599bbdabdbf032ad31b4b99a8f7323c69b969759a31b5c1e41",
    "flat-three": "d62a8d56d26344c8f11c9621291900014fbabe104545fa46ca3e2d04f71caff9",
}


def omit_reproducible_meshes(info):
    if info.isdir() and Path(info.name).name == "assets":
        return None
    return info


def load(path):
    return json.loads(path.read_text())


def test_terrain_motion_distill(tmp_path, capsys):
    for name, digest in DIGESTS.items():
        assert sha256((FIXTURE / f"{name}.pt").read_bytes()).hexdigest() == digest
    output = tmp_path / "terrain-motion-distill"
    with capsys.disabled():
        subprocess.run(
            [sys.executable, str(FIXTURE / "run.py"), str(FIXTURE), str(output)],
            check=True,
            timeout=900,
        )
        config = load(output / "config.json")
        eligibility = load(output / "demonstrations" / "eligibility.json")
        assert len(eligibility) == 5
        qualified = [name for name, row in eligibility.items() if row["target"]["pass"]]
        assert qualified == config["eligible_paths"]
        expected = {"source"}
        if config["rows"]:
            assert config["rows"]["backward"] == 300 * sum(
                name.startswith("backward") for name in qualified
            )
            assert config["rows"]["left"] == 300 * sum(
                name.startswith("left") for name in qualified
            )
            assert config["rows"]["preserve"] > 2000
            assert (output / "labels.pt").is_file()
            expected.update(
                f"{arm}-policy-{step:04d}"
                for arm in ("motion-only", "preserve")
                for step in (100, 250, 500)
            )
        else:
            assert not qualified or len({name.split("-", 1)[0] for name in qualified}) == 1
        assert set(load(output / "summary.json")) == expected
        for name in expected:
            flat = load(output / "flat" / name / "summary.json")
            terrain = load(output / "terrain" / name / "summary.json")
            assert len(flat) == terrain["total"] == 10
            assert terrain["split"] == "development" and terrain["seed"] == 103
            assert len(load(output / "settling" / name / "summary.json")) == 8
            assert len(load(output / "movement" / name / "summary.json")) == 6
        for name in ("run.py", "evaluate.py"):
            shutil.copyfile(FIXTURE / name, output / name)
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}.pt\n" for name, digest in DIGESTS.items())
        )
        path = tmp_path / "terrain-motion-distill.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            archive.add(output, arcname=output.name, filter=omit_reproducible_meshes)
        payload = base64.b64encode(path.read_bytes()).decode()
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
