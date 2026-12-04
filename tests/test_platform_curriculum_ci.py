"""Run the optional Genesis terrain regressions on hosted Linux."""

import subprocess


def test_optional_genesis_terrain_regressions():
    subprocess.run(
        [
            "uv",
            "run",
            "--locked",
            "--extra",
            "genesis",
            "pytest",
            "-q",
            "tests/test_genesis_terrain.py",
        ],
        check=True,
        timeout=480,
    )
