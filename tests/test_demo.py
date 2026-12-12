import csv
import json
import os
import shutil
import subprocess
import sys
import tarfile
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from go2_stride import demo as demo_module
from go2_stride.assets import MUJOCO_MENAGERIE_COMMIT, default_go2_scene_path
from go2_stride.interface import ControlConfig
from go2_stride.mujoco.control import MuJoCoPolicy, body_velocity
from go2_stride.mujoco.eval import evaluate_policy_in_mujoco
from go2_stride.mujoco.eval import main as evaluate
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.rl.policy import ActorCritic, load_policy, save_policy

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "demo.py"


def _offline_latest(monkeypatch):
    def unavailable(cache):
        raise demo_module.LatestUnavailable("offline test")

    monkeypatch.setattr(demo_module, "resolve_latest", unavailable)


def _fake_gh(tmp_path, monkeypatch, releases, markers):
    payload = tmp_path / "releases.json"
    payload.write_text(json.dumps(releases), encoding="utf-8")
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()
    for tag, body in markers.items():
        (marker_dir / f"{tag}.json").write_text(json.dumps(body), encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "gh.py"
    script.write_text(
        "import shutil, sys\n"
        "from pathlib import Path\n"
        f"payload = Path({str(payload)!r})\n"
        f"markers = Path({str(marker_dir)!r})\n"
        "args = sys.argv[1:]\n"
        "if args[:1] == ['api']:\n"
        "    sys.stdout.write(payload.read_text())\n"
        "elif args[:2] == ['release', 'download']:\n"
        "    tag = args[2]\n"
        "    output = Path(args[args.index('--output') + 1])\n"
        "    shutil.copyfile(markers / (tag + '.json'), output)\n"
        "else:\n"
        "    sys.exit(2)\n",
        encoding="utf-8",
    )
    # Windows cannot execute a shebang script. Keep the real child-process
    # boundary, but run the fixture through this test environment's Python.
    monkeypatch.setattr(demo_module, "_gh", lambda: str(script))
    run = subprocess.run

    def run_fixture(command, **kwargs):
        if command[0] == str(script):
            command = [sys.executable, *command]
        return run(command, **kwargs)

    monkeypatch.setattr(demo_module.subprocess, "run", run_fixture)


def _marker(tag, sha, terrain="flat", split="rough-development"):
    return {
        "asset": f"{tag}.tar.gz",
        "checkpoint": f"{tag}/policy.pt",
        "sha256": sha * 64,
        "terrain": terrain,
        "split": split,
        "description": f"{tag} policy",
    }


@pytest.fixture
def demo():
    return demo_module


def test_demo_lists_and_loads_a_checked_release_member_offline(demo, monkeypatch, tmp_path, capsys):
    _offline_latest(monkeypatch)
    monkeypatch.setenv("GO2_STRIDE_CACHE_DIR", str(tmp_path / "cache-root"))
    default, presets = demo.load_presets(demo.MANIFEST)
    assert default == "perceptive-terrain-command"
    assert {"flat-walking", "forward-stop", "rough-pilot"} <= presets.keys()
    assert demo.main(["--list"]) == 0
    output = capsys.readouterr().out
    assert "latest (fallback) -> go2-perceptive-terrain-commands" in output
    assert "pinned -> perceptive-terrain-command" in output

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


def test_default_demo_smokes_the_requested_terrain_first(demo, monkeypatch, tmp_path, capsys):
    _offline_latest(monkeypatch)
    monkeypatch.setattr(demo, "default_cache_root", lambda: tmp_path / "cache")
    default, presets = demo.load_presets(demo.MANIFEST)
    assert presets[default] == presets["perceptive"]
    checkpoint = tmp_path / "demo-smoke.pt"
    save_policy(checkpoint, ActorCritic(), ControlConfig())
    monkeypatch.setattr(demo, "preset_checkpoint", lambda preset, cache: checkpoint)
    assert demo.main(["--terrain", "slope", "--smoke-steps", "2"]) == 0
    output = capsys.readouterr().out
    assert output.index("ramp: 2 finite control steps") < output.index(
        "flat: 2 finite control steps"
    )
    assert "rough: 2 finite control steps" in output


def test_latest_resolves_newest_marked_release(demo, monkeypatch, tmp_path):
    releases = [
        {
            "tag_name": "newest-unmarked",
            "published_at": "2026-12-09T00:00:00Z",
            "draft": False,
            "prerelease": False,
            "assets": [{"name": "weights.pt"}],
        },
        {
            "tag_name": "marked-new",
            "published_at": "2026-12-08T12:00:00Z",
            "draft": False,
            "prerelease": False,
            "assets": [{"name": "go2-demo.json"}],
        },
        {
            "tag_name": "marked-old",
            "published_at": "2026-12-07T12:00:00Z",
            "draft": False,
            "prerelease": False,
            "assets": [{"name": "go2-demo.json"}],
        },
        {
            "tag_name": "marked-prerelease",
            "published_at": "2026-12-10T00:00:00Z",
            "draft": False,
            "prerelease": True,
            "assets": [{"name": "go2-demo.json"}],
        },
    ]
    markers = {
        "marked-new": _marker("marked-new", "a"),
        "marked-old": _marker("marked-old", "b"),
        "marked-prerelease": _marker("marked-prerelease", "c"),
    }
    _fake_gh(tmp_path, monkeypatch, releases, markers)
    cache = tmp_path / "cache"
    preset = demo.resolve_latest(cache)
    assert preset.release_tag == "marked-new"
    assert preset.asset == "marked-new.tar.gz"
    assert preset.sha256 == "a" * 64
    assert demo.cached_latest(cache) == preset
    assert "marked-prerelease" not in (cache / "latest.json").read_text()


def test_latest_without_gh_uses_cache_then_pinned(demo, monkeypatch, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    cached = demo.Preset(
        "cached",
        "cached.tar.gz",
        "cached/policy.pt",
        "c" * 64,
        "flat",
        "cached policy",
        "rough-development",
    )
    (cache / "latest.json").write_text(
        json.dumps(
            {
                "release_tag": cached.release_tag,
                "published_at": "2026-12-08T00:00:00Z",
                "asset": cached.asset,
                "checkpoint": cached.checkpoint,
                "sha256": cached.sha256,
                "terrain": cached.terrain,
                "split": cached.split,
                "description": cached.description,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(demo, "_gh", lambda: (_ for _ in ()).throw(demo.LatestUnavailable("no gh")))
    pinned = demo.Preset(
        "pinned", "pinned.tar.gz", "pinned/policy.pt", "d" * 64, "flat", "pinned policy"
    )
    got, note = demo.latest_or_fallback(cache, pinned)
    assert got == cached
    assert "using cached cached" in note
    got, note = demo.latest_or_fallback(tmp_path / "empty", pinned)
    assert got == pinned
    assert "using pinned pinned" in note


def test_latest_rejects_a_marker_without_a_valid_digest(demo, monkeypatch, tmp_path):
    releases = [
        {
            "tag_name": "bad-marker",
            "published_at": "2026-12-08T00:00:00Z",
            "draft": False,
            "prerelease": False,
            "assets": [{"name": "go2-demo.json"}],
        }
    ]
    marker = _marker("bad-marker", "a") | {"sha256": "not-a-digest"}
    _fake_gh(tmp_path, monkeypatch, releases, {"bad-marker": marker})
    with pytest.raises(demo.LatestUnavailable, match="invalid go2-demo.json"):
        demo.resolve_latest(tmp_path / "cache")


def test_stair_exit_uses_distinct_scenes_and_preserves_recorded_drops(demo, tmp_path):
    stairs = demo.terrain_recipe("stairs", "rough-development")
    legacy = {
        key: value
        for key, value in stairs.items()
        if key not in {"stair_descent", "overlapping_stairs"}
    }
    drop = demo.prepare_scene(tmp_path, legacy)
    descent = demo.prepare_scene(tmp_path, stairs)
    current_drop = demo.prepare_scene(
        tmp_path, demo.terrain_recipe("stairs", "rough-development", stair_descent=False)
    )
    assert len({drop, current_drop, descent}) == 3

    def stair_heights(scene):
        model = Go2MuJoCoSim(scene / "scene.xml").model
        return [
            geom.pos[2] + geom.size[2]
            for geom in (model.geom(i) for i in range(model.ngeom))
            if geom.name.startswith("stride_descent_")
        ]

    assert stair_heights(drop) == stair_heights(current_drop) == []
    assert stair_heights(descent) == pytest.approx([0.36, 0.24, 0.12])
    assert json.loads((drop / "terrain.json").read_text())["route_goal_x_m"] == pytest.approx(1.81)
    assert json.loads((descent / "terrain.json").read_text())["route_goal_x_m"] == pytest.approx(
        4.68
    )


@pytest.mark.parametrize("descent", [False, True])
def test_continuous_stair_top_is_selected_by_the_recorded_recipe(demo, tmp_path, descent):
    def recipe(kind, continuous):
        return demo.terrain_recipe(
            kind,
            "rough-development",
            stair_descent=descent,
            continuous_stair_top=continuous,
            original_contacts=True,
        )

    assert recipe("ramp", True) == recipe("ramp", False)
    old = recipe("stairs", False)
    assert "continuous_stair_top" not in old
    original = demo.prepare_scene(tmp_path, old)
    recorded = json.loads(json.dumps(recipe("stairs", True)))
    joined = demo.prepare_scene(tmp_path, recorded)
    assert joined != original
    assert demo.prepare_scene(tmp_path, old) == original
    assert demo.prepare_scene(tmp_path, recorded) == joined
    assert json.loads((joined / "terrain.json").read_text())["continuous_stair_top"]


@pytest.mark.parametrize("kind", ["rough", "rubble"])
def test_demo_shortens_only_foot_contact_time_on_heightfields(demo, tmp_path, kind):
    live = demo.terrain_recipe(kind, "rough-development")
    old = demo.terrain_recipe(kind, "rough-development", original_contacts=True)
    previous = demo.prepare_scene(tmp_path, old)
    current = demo.prepare_scene(tmp_path, json.loads(json.dumps(live)))
    assert current != previous
    assert (previous / "scene.xml").read_bytes() == (current / "scene.xml").read_bytes()
    before = Go2MuJoCoSim(previous / "scene.xml").model
    after = Go2MuJoCoSim(current / "scene.xml").model
    feet = [before.geom(leg).id for leg in ("FL", "FR", "RL", "RR")]
    expected = before.geom_solref.copy()
    np.testing.assert_array_equal(expected[feet, 0], 0.020)
    expected[feet, 0] = 0.005
    np.testing.assert_array_equal(after.geom_solref, expected)
    np.testing.assert_array_equal(after.geom_solimp, before.geom_solimp)
    np.testing.assert_array_equal(after.geom_friction, before.geom_friction)


def test_demo_stairs_support_the_sunken_forefoot_without_pinning_it(demo, tmp_path):
    def normals(original, x, z):
        recipe = demo.terrain_recipe("stairs", "rough-development", original_contacts=original)
        directory = demo.prepare_scene(tmp_path, recipe)
        sim = Go2MuJoCoSim(directory / "scene.xml")
        sim.reset_to_standing()
        foot = sim.model.geom("FR").id
        sim.data.qpos[[0, 2]] += [x, z] - sim.data.geom_xpos[foot, [0, 2]]
        mujoco.mj_forward(sim.model, sim.data)
        return sorted(
            tuple(c.frame[:3] * (-1 if c.geom[0] == foot else 1))
            for c in sim.data.contact
            if foot in c.geom
        )

    # At 1.298 s in the 1.2 m/s ascent the ball centre lies below the first tread.
    x, z = 0.8908238589092515, 0.10819595896861942
    np.testing.assert_allclose(normals(True, x, z), [(-1, 0, 0), (1, 0, 0)])
    np.testing.assert_allclose(normals(False, x, z), [(-1, 0, 0), (0, 0, 1)])
    # Mirror the same intrusion on the way down. The landing spans 1.37 to 3.61 m.
    np.testing.assert_allclose(normals(False, 1.37 + 3.61 - x, z), [(0, 0, 1), (1, 0, 0)])
    np.testing.assert_allclose(normals(False, 1.61012, 0.46849), [(0, 0, 1)])


@pytest.mark.parametrize("video", [False, True], ids=["headless", "video"])
def test_demo_assembles_four_scenes_and_replays_local_commands(demo, monkeypatch, tmp_path, video):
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
    episodes = ((0, 0), (0, 1), (1, 0), (1, 0), (2, 0), (3, 0))
    scene_dirs = []

    def run_local_controller(checkpoint, args):
        paths = [Path(args[i + 1]) for i, arg in enumerate(args) if arg == "--terrain-dir"]
        scene_dirs.extend(paths)
        assert [p.name for p in paths] == ["ramp", "flat", "stairs", "obstacles"]
        models = [Go2MuJoCoSim(path / "scene.xml") for path in paths]
        policy, control = load_policy(checkpoint)
        for scene_index, reset in episodes:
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

    monkeypatch.setattr(demo, "live_demo", run_local_controller)
    assert (
        demo.main(
            ["--checkpoint", str(checkpoint), "--terrain", "ramp", "--session-dir", str(session)]
        )
        == 0
    )

    env = os.environ.copy()
    if video and sys.platform == "linux":
        env.update(MUJOCO_GL="egl", LIBGL_ALWAYS_SOFTWARE="1")
    replay = subprocess.run(
        [sys.executable, str(SCRIPT), "--replay", str(session), *([] if video else ["--no-video"])],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert replay.returncode == 0, replay.stderr
    output = session / "replay"
    metrics = json.loads((output / "metrics.json").read_text())
    assert [(run["scene_index"], run["reset"]) for run in metrics] == list(episodes)
    for index, run in enumerate(metrics):
        assert run["completed_steps"] == run["total_steps"] == 2
        assert run["finite"]
        if video:
            assert (output / run["video"]).stat().st_size > 0
        else:
            assert run["video"] is None
        with (output / run["trajectory"]).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row, original in zip(rows, records[index * 2 : index * 2 + 2], strict=True):
            command = [float(row[f"cmd_{axis}"]) for axis in ("vx_m_s", "vy_m_s", "wz_rad_s")]
            measured = [float(row[f"meas_{axis}"]) for axis in ("vx_m_s", "vy_m_s", "wz_rad_s")]
            assert command == original["command"]
            assert measured == pytest.approx(original["measured"], abs=1e-8)

        with (output / run["foot_trajectory"]).open(newline="") as stream:
            feet = list(csv.DictReader(stream))
        assert len(feet) == 4 * len(rows)
        for tick, row in enumerate(rows):
            sampled_feet = feet[4 * tick : 4 * (tick + 1)]
            assert [foot["foot"] for foot in sampled_feet] == ["FL", "FR", "RL", "RR"]
            assert [foot["sim_time_s"] for foot in sampled_feet] == [row["sim_time_s"]] * 4

        # Compare the complete exported evidence against the fixed evaluator,
        # driven by this episode's original commands rather than a terrain preset.
        fixed = tmp_path / f"fixed-{index}"
        fixed.mkdir()
        episode_rows = records[index * 2 : index * 2 + 2]
        schedule = demo.command_schedule(episode_rows, ControlConfig().period_s)
        commands = fixed / "commands.json"
        commands.write_text(json.dumps([asdict(segment) for segment in schedule]))
        assert (
            evaluate(
                [
                    str(checkpoint),
                    "--terrain-dir",
                    str(scene_dirs[run["scene_index"]]),
                    "--schedule",
                    str(commands),
                    "--no-stop-on-fall",
                    "--metrics-out",
                    str(fixed / "metrics.json"),
                    "--trajectory-out",
                    str(fixed / "velocity.csv"),
                    "--foot-trajectory-out",
                    str(fixed / "feet.csv"),
                ]
            )
            == 0
        )
        fixed_metrics = json.loads((fixed / "metrics.json").read_text())
        assert {key: run[key] for key in fixed_metrics} == fixed_metrics
        assert run["scenario"]["terrain"] == scene_dirs[run["scene_index"]].name
        assert run["scenario"]["protocol"] == "custom"
        assert run["route_completed"] is False  # Free driving did not target the finish.
        assert ("obstacle_clearance" in run) == (
            run["scenario"]["terrain"] in ("stairs", "obstacles")
        )
        assert (output / run["trajectory"]).read_bytes() == (fixed / "velocity.csv").read_bytes()
        assert (output / run["foot_trajectory"]).read_bytes() == (fixed / "feet.csv").read_bytes()


def test_demo_replays_all_commands_after_a_fall_without_changing_the_motion(demo, tmp_path):
    checkpoint = tmp_path / "policy.pt"
    policy, control = ActorCritic(), ControlConfig()
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            parameter.zero_()
    save_policy(checkpoint, policy, control)
    recipe = demo.terrain_recipe("flat", "development")
    cache = tmp_path / "cache"
    scene_dir = demo.prepare_scene(cache, recipe)
    scene_path = scene_dir / "scene.xml"
    scene = ET.parse(scene_path)
    # Force a reproducible torso contact between the feet as the robot settles.
    ET.SubElement(
        scene.getroot().find("worldbody"),
        "geom",
        type="box",
        size="0.09 0.08 0.02",
        pos="0 0 0.205",
    )
    scene.write(scene_path, encoding="unicode")
    session = tmp_path / "session"
    demo.record_session(session, checkpoint, "local fixture", [recipe])
    player = MuJoCoPolicy(Go2MuJoCoSim(scene_path), policy, control)
    player.reset()
    rows = []
    for command in [[0.0, 0.0, 0.0]] * 10 + [list(control.command_max)] * 15:
        state = player.step(command)
        rows.append(
            {
                "scene_index": 0,
                "reset": 0,
                "sim_time_s": state.sim_time_s,
                "command": command,
                "measured": body_velocity(state).tolist(),
            }
        )
    (session / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    baseline, trajectory = evaluate_policy_in_mujoco(
        policy,
        control,
        demo.command_schedule(rows, control.period_s),
        scene_path,
        stop_on_fall=False,
    )

    output = session / "replay"
    demo.replay_session(session, output, cache, video=False)
    result = json.loads((output / "metrics.json").read_text())[0]
    assert {key: result[key] for key in asdict(baseline)} == json.loads(
        json.dumps(asdict(baseline))
    )
    assert result["fell"] and result["finite"]
    assert result["completed_steps"] == result["total_steps"] == len(rows)
    assert result["survival_time_s"] < rows[-1]["sim_time_s"]
    with (output / result["trajectory"]).open(newline="") as stream:
        replayed = list(csv.DictReader(stream))
    assert len(replayed) == len(rows)
    for actual, original, reference in zip(replayed, rows, trajectory, strict=True):
        assert {key: (float(value) if value else None) for key, value in actual.items()} == asdict(
            reference
        )
        assert [float(actual[f"cmd_{axis}"]) for axis in ("vx_m_s", "vy_m_s", "wz_rad_s")] == (
            original["command"]
        )
        assert [float(actual[f"meas_{axis}"]) for axis in ("vx_m_s", "vy_m_s", "wz_rad_s")] == (
            original["measured"]
        )
    with (output / result["foot_trajectory"]).open(newline="") as stream:
        feet = list(csv.DictReader(stream))
    assert len(feet) == 4 * len(rows)
    for tick, row in enumerate(replayed):
        sampled_feet = feet[4 * tick : 4 * (tick + 1)]
        assert [foot["foot"] for foot in sampled_feet] == ["FL", "FR", "RL", "RR"]
        assert [foot["sim_time_s"] for foot in sampled_feet] == [row["sim_time_s"]] * 4
