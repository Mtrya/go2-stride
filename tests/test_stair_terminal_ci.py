"""One-off independent replay of three archived stair cases."""

import base64
import json
import tarfile
from pathlib import Path

import mujoco

from go2_stride.mujoco.eval import main as evaluate
from go2_stride.mujoco.terrain import generate_terrain

FIXTURE = Path(__file__).with_name("stair_terminal_fixture")
CASES = (
    ("balanced-25", "balanced-0150.pt", "stairs-1", False, False),
    ("balanced-45", "balanced-0150.pt", "stairs-2", True, True),
    ("pause-25", "pause-0150.pt", "stairs-1", True, False),
)


def test_replay_terminal_stair_cases(tmp_path, capsys):
    output = tmp_path / "stair-terminal"
    output.mkdir()
    for layout in ("stairs-1", "stairs-2"):
        info = json.loads((FIXTURE / f"{layout}.json").read_text())
        generate_terrain(
            tmp_path / layout,
            "stairs",
            info["split"],
            seed=info["seed"],
            parameter_overrides=info["parameters"],
        )
    for name, checkpoint, layout, route, fell in CASES:
        metrics = output / f"{name}.json"
        assert (
            evaluate(
                [
                    str(FIXTURE / checkpoint),
                    "--terrain-dir",
                    str(tmp_path / layout),
                    "--schedule",
                    str(FIXTURE / "cross.json"),
                    "--track-obstacle-contact",
                    "--metrics-out",
                    str(metrics),
                    "--trajectory-out",
                    str(output / f"{name}-velocity.csv"),
                    "--foot-trajectory-out",
                    str(output / f"{name}-feet.csv"),
                ]
            )
            == 0
        )
        result = json.loads(metrics.read_text())
        assert result["route_completed"] is route and result["fell"] is fell
        assert result["first_obstacle_contact"] is not None

    (output / "runtime.json").write_text(json.dumps({"mujoco": mujoco.__version__}))
    archive = tmp_path / "stair-terminal.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=6) as stream:
        stream.add(output, arcname=output.name)
    payload = base64.b64encode(archive.read_bytes()).decode()
    with capsys.disabled():
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
