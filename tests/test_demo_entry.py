from pathlib import Path

import pytest

from go2_stride import demo


def test_manifest_selects_release_pointers():
    default, presets = demo.load_presets(demo.MANIFEST)
    pinned = presets[default]
    assert pinned == presets["perceptive"] == presets["perceptive-rough-0400"]
    assert pinned.release_tag == "go2-570-local-rerun"
    assert pinned.asset == "go2-570-local-rerun.tar.gz"
    assert pinned.checkpoint == "go2-570-local-rerun/570-rerun/full/policy-0400.pt"
    assert pinned.sha256 == "c53474fdd13bc56afd36e20f6b30fe5ecad297211f38c44cbb17c449890634e2"
    assert (pinned.terrain, pinned.split) == ("flat", "rough-development")
    assert presets["perceptive-terrain-command"].checkpoint.endswith("/policy-0100.pt")
    assert presets["perceptive-clean-7200"].asset == "go2-final-7200.pt"
    assert (
        presets["perceptive-clean-7200"].sha256
        == "3814059cc4d28db1cb342977b5c7e81bb73d2d7707c636567dbfa4941435ce48"
    )
    assert presets["proprioceptive"] == presets["proprioceptive-v3"]


def test_default_and_alias_terrain_dispatch(monkeypatch, tmp_path, capsys):
    def unavailable(cache):
        raise demo.LatestUnavailable("offline test")

    monkeypatch.setattr(demo, "resolve_latest", unavailable)
    monkeypatch.setenv("GO2_STRIDE_CACHE_DIR", str(tmp_path / "cache-root"))
    checkpoint = tmp_path / "policy.pt"
    checkpoint.write_bytes(b"checkpoint")
    selected = []
    verified = []

    def resolve(preset, cache):
        selected.append(preset)
        return checkpoint

    monkeypatch.setattr(demo, "preset_checkpoint", resolve)
    monkeypatch.setattr(
        demo, "prepare_scene", lambda cache, recipe: Path(recipe["split"], recipe["terrain"])
    )
    monkeypatch.setattr(demo, "live_demo", lambda weight, live: 0)
    monkeypatch.setattr(
        demo, "smoke_demo", lambda weight, scenes, steps: verified.append((weight, scenes, steps))
    )
    assert demo.main([]) == 0
    assert (
        demo.main(["--policy", "proprioceptive", "--terrain", "slope", "--smoke-steps", "3"]) == 0
    )
    assert selected[0] == demo.load_presets(demo.MANIFEST)[1]["perceptive"]
    assert selected[1].release_tag == "go2-556-proprio-v3"
    weight, scenes, steps = verified[0]
    assert weight == checkpoint and steps == 3
    assert [scene.name for scene in scenes] == [
        "ramp",
        "flat",
        "stairs",
        "obstacles",
        "rough",
        "rubble",
    ]
    assert all(scene.parent.name == "rough-development" for scene in scenes)
    assert f"SHA-256: {demo.digest(checkpoint)}" in capsys.readouterr().out


def test_unknown_policy_suggests_list(capsys):
    with pytest.raises(SystemExit) as error:
        demo.main(["--policy", "missing"])
    assert error.value.code == 2
    assert "Use --list" in capsys.readouterr().err
