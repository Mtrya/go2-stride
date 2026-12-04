"""Run the optional Genesis training and terrain regressions on hosted Linux."""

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
            "tests/test_genesis_training.py",
            "tests/test_genesis_transitions.py",
        ],
        check=True,
        timeout=480,
    )
