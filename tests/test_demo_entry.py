from pathlib import Path

import pytest

from go2_stride import demo


def test_manifest_selects_release_pointers():
    default, presets = demo.load_presets(demo.MANIFEST)
    assert presets[default] == presets["perceptive"]
    assert presets["perceptive"].sha256 != presets["proprioceptive"].sha256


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
    monkeypatch.setattr(demo, "terrain_recipe", lambda kind, split: (kind, split))
    monkeypatch.setattr(demo, "prepare_scene", lambda cache, recipe: Path(*recipe[::-1]))
    monkeypatch.setattr(demo, "live_demo", lambda weight, live: 0)
    monkeypatch.setattr(
        demo, "smoke_demo", lambda weight, scenes, steps: verified.append((weight, scenes, steps))
    )
    assert demo.main([]) == 0
    assert (
        demo.main(["--policy", "proprioceptive", "--terrain", "slope", "--smoke-steps", "3"]) == 0
    )
    assert selected[0].release_tag == "go2-perceptive-terrain-commands"
    assert selected[1].release_tag == "go2-proprioceptive-kinematic-height"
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
