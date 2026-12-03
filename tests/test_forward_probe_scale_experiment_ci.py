"""Run the forward height scale diagnostic and archive its raw data."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("forward_scale_fixture")
SOURCE_DIGESTS = {
    "policy-0050.pt": "aa1bfdf5c476e2c92c87a8b6aa986ae644c512d20c5758b8573a315171d36b54",
    "policy-0100.pt": "e0a3232f8cf0187553afc60e953c3a2db0ce7faa0cb392160467c049969bd504",
}


def test_forward_probe_scale_diagnostic(tmp_path, capsys):
    for weight, expected in SOURCE_DIGESTS.items():
        assert sha256((FIXTURE / weight).read_bytes()).hexdigest() == expected
    output = tmp_path / "forward-probe-scale"
    with capsys.disabled():
        subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "--extra",
                "genesis",
                "python",
                str(FIXTURE / "measure.py"),
                str(FIXTURE),
                str(output),
            ],
            check=True,
        )
    replay = json.loads((output / "mujoco-probes.json").read_text())
    assert len(replay) == 4
    assert all(case["approach"]["nonflat_ticks"] > 0 for case in replay.values())
    training = json.loads((output / "genesis-ppo.json").read_text())
    assert training["number_of_gradients"] > 0
    assert training["observations"]["forward_height"]["changed_weight_rms"] > 0
    for name in ("measure.py", "height-config.json"):
        shutil.copyfile(FIXTURE / name, output / name)
    shutil.copytree(FIXTURE / "scenes", output / "scenes")
    (output / "source-sha256.json").write_text(json.dumps(SOURCE_DIGESTS, indent=2) + "\n")
    archive = tmp_path / "forward-probe-scale.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=6) as stream:
        stream.add(output, arcname=output.name)
    payload = base64.b64encode(archive.read_bytes()).decode()
    with capsys.disabled():
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
