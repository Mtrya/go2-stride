import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from go2_stride.assets import MUJOCO_MENAGERIE_COMMIT, default_go2_scene_path
from go2_stride.interface import ControlConfig
from go2_stride.mujoco.control import MuJoCoPolicy, body_velocity
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.rl.policy import ActorCritic, load_policy, save_policy

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "demo.py"


@pytest.fixture
def demo(monkeypatch):
    spec = importlib.util.spec_from_file_location("go2_demo", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_demo_lists_and_loads_a_checked_release_member_offline(demo, monkeypatch, tmp_path, capsys):
    default, presets = demo.load_presets(demo.MANIFEST)
    assert default == "forward-stop"
    assert {"flat-walking", "forward-stop", "rough-pilot"} <= presets.keys()
    assert demo.main(["--list"]) == 0
    assert "default -> forward-stop" in capsys.readouterr().out

    checkpoint = tmp_path / "source.pt"
    save_policy(checkpoint, ActorCritic(), ControlConfig())
    preset = demo.Preset(
        "fixture",
        "data.tar.gz",
        "training/checkpoint.pt",
        demo.digest(checkpoint),
        "flat",
        "Fixture policy",
    )
    downloads = []

    def copy_release(preset, archive):
        downloads.append(preset.release_tag)
        with tarfile.open(archive, "w:gz") as bundle:
            bundle.add(checkpoint, arcname=preset.checkpoint)

    monkeypatch.setattr(demo, "download_release", copy_release)
    cache = tmp_path / "cache"
    obtained = demo.preset_checkpoint(preset, cache)
    assert obtained.read_bytes() == checkpoint.read_bytes()
    assert demo.preset_checkpoint(preset, cache) == obtained
    assert downloads == ["fixture"]
    policy, _ = load_policy(obtained)
    assert isinstance(policy, ActorCritic)


def test_demo_assembles_four_scenes_and_replays_local_commands(demo, monkeypatch, tmp_path):
    cache_root = tmp_path / "cache"
    shutil.copytree(
        default_go2_scene_path().parent,
        cache_root / "mujoco_menagerie" / MUJOCO_MENAGERIE_COMMIT / "unitree_go2",
    )
    monkeypatch.setenv("GO2_STRIDE_CACHE_DIR", str(cache_root))
    checkpoint = tmp_path / "policy.pt"
    save_policy(checkpoint, ActorCritic(), ControlConfig())
    session = tmp_path / "live"
    records = []

    def run_local_controller(args):
        paths = [Path(args[i + 1]) for i, arg in enumerate(args) if arg == "--terrain-dir"]
        assert [p.name for p in paths] == ["ramp", "flat", "stairs", "obstacles"]
        models = [Go2MuJoCoSim(path / "scene.xml") for path in paths]
        policy, control = load_policy(args[0])
        for scene_index, reset in ((0, 0), (0, 1), (1, 0)):
            player = MuJoCoPolicy(models[scene_index], policy, control)
            player.reset()
            for command in ([0.0, 0.0, 0.0], [0.3, 0.05, -0.1]):
                state = player.step(command)
                records.append(
                    {
                        "scene_index": scene_index,
                        "reset": reset,
                        "sim_time_s": state.sim_time_s,
                        "command": command,
                        "measured": body_velocity(state).tolist(),
                    }
                )
        path = Path(args[args.index("--trace-out") + 1])
        path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        return 0

    monkeypatch.setattr(demo.teleop, "main", run_local_controller)
    assert (
        demo.main(
            ["--checkpoint", str(checkpoint), "--terrain", "ramp", "--session-dir", str(session)]
        )
        == 0
    )

    replay = subprocess.run(
        [sys.executable, str(SCRIPT), "--replay", str(session)],
        env=os.environ | {"MUJOCO_GL": "egl", "LIBGL_ALWAYS_SOFTWARE": "1"},
        check=False,
        capture_output=True,
        text=True,
    )
    assert replay.returncode == 0, replay.stderr
    output = session / "replay"
    metrics = json.loads((output / "metrics.json").read_text())
    assert [(run["scene_index"], run["reset"]) for run in metrics] == [(0, 0), (0, 1), (1, 0)]
    for index, run in enumerate(metrics):
        assert run["completed_steps"] == run["total_steps"] == 2
        assert run["finite"]
        assert (output / run["video"]).stat().st_size > 0
        with (output / run["trajectory"]).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row, original in zip(rows, records[index * 2 : index * 2 + 2], strict=True):
            command = [float(row[f"cmd_{axis}"]) for axis in ("vx_m_s", "vy_m_s", "wz_rad_s")]
            measured = [float(row[f"meas_{axis}"]) for axis in ("vx_m_s", "vy_m_s", "wz_rad_s")]
            assert command == original["command"]
            assert measured == pytest.approx(original["measured"], abs=1e-8)
