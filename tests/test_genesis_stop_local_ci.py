"""Run and archive the continuous near-zero command comparison."""

import base64
import json
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

FIXTURE = Path(__file__).with_name("genesis_stop_local_fixture")
DIGESTS = {
    "terrain.pt": "4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412",
    "reverse.pt": "7b12c87a471d511b3bdc0a388d254ae54aba779e9d5e5c5be78e13de1e54f592",
    "turn-right.pt": "2a49f1ea4604a5112df303b4e1d40ff06b08aed0fddb6cecbac5cfd7f6a0e349",
    "turn-left.pt": "d5465892242955cbb15cbd933238070a3bca8ec4417cb1fc90f18767cf6dc167",
    "anchor-32-4.pt": "57d80be2ea423938a61dfc293629118ac2f712c27fafdadf3a4bfadafdadff41",
}


def check_trial(output, routes, rounds):
    report = json.loads((output / "summary.json").read_text())
    check = json.loads((output / "checks.json").read_text())
    manifest = json.loads((output / "scenes.json").read_text())
    assert check["bands"] == {"base": 0.0, "narrow": 0.04, "wide": 0.08}
    assert len(check["fit"]) == rounds
    assert set(report) == set(check["bands"])
    assert set(manifest["commands"]) == set(report["base"]) and len(report["base"]) == routes
    name = "right-direct-long-stop"
    movement = manifest["commands"][name][0]
    prefix = round(movement["duration_s"] / manifest["period_s"])
    for label, results in report.items():
        assert set(results) == set(report["base"])
        assert (output / f"{label}.pt").stat().st_size > 0
        assert all(result["rollout"]["finite"] for result in results.values())
        assert len(check["maximum_action_steps"][label]) == 3
        for suffix, multiplier in ((".csv", 1), ("-feet.csv", 4), ("-actions.csv", 1)):
            filename = f"{name}{suffix}"
            expected = (output / "base" / filename).read_bytes().splitlines()
            actual = (output / label / filename).read_bytes().splitlines()
            limit = 1 + prefix * multiplier
            assert len(actual) >= limit and actual[:limit] == expected[:limit], (label, filename)


def test_genesis_stop_local(tmp_path, capsys):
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
    smoke = tmp_path / "smoke"
    output = tmp_path / "genesis-stop-local"
    with capsys.disabled():
        subprocess.run([*command, str(smoke), "--smoke"], check=True, timeout=480)
        check_trial(smoke, 8, 2)
        print("GO2_STOP_LOCAL smoke OK; full comparison started", flush=True)
        subprocess.run([*command, str(output)], check=True, timeout=1800)
        check_trial(output, 55, 4)
        for path in FIXTURE.glob("*.py"):
            shutil.copyfile(path, output / path.name)
        shutil.copyfile(__file__, output / "ci.py")
        (output / "weights-sha256.txt").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in DIGESTS.items())
        )
        archive_path = tmp_path / "genesis-stop-local.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(output, arcname=output.name)
        data = base64.b64encode(archive_path.read_bytes()).decode()
        for offset in range(0, len(data), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {data[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(data)}", flush=True)
