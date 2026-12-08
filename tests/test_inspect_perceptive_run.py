"""Regression checks for the #409 training artifact verifier."""

import importlib.util
import json
from copy import deepcopy
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path

import pytest

from go2_stride.rl.policy import ActorCritic, save_policy

SCRIPT = Path(__file__).resolve().parents[1] / "tools/inspect_perceptive_run.py"
SPEC = importlib.util.spec_from_file_location("inspect_perceptive_run", SCRIPT)
inspect = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(inspect)


def test_inspector_distinguishes_maneuver_exposure_and_course_progress(tmp_path):
    recipe = inspect.read_settings(inspect.RECIPE)
    settings = inspect.build_model_settings(
        recipe, terrain_probe_count=len(inspect.HEIGHT_PROBES_M)
    )
    config = recipe | {
        "terrain": recipe["terrain"] | {"kind_order": inspect.TERRAIN_ORDER},
        "policy": asdict(settings.policy_config),
        "control": asdict(settings.control),
        "device": "fixture",
        "genesis_version": "fixture",
        "torch_version": "fixture",
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    checkpoint = tmp_path / "policy-0100.pt"
    save_policy(checkpoint, ActorCritic(settings.policy_config), settings.control)
    with checkpoint.open("rb") as stream:
        expected_hash = file_digest(stream, "sha256").hexdigest()

    log = tmp_path / "training.jsonl"
    rows = []
    for update in range(1, 101):
        crossed = int(update >= 60)
        phases = {kind: dict.fromkeys(inspect.PHASES, 0) for kind in inspect.TERRAIN_ORDER}
        phases["ramp"]["stop"] = 4 if 40 <= update < 45 else 0
        phases["ramp"]["first_turn"] = 3 if 42 <= update < 45 else 0
        rows.append(
            {
                "iteration": update,
                "transitions": update * 3072,
                "height_scan_noise": {
                    "scale": min((update - 1) / 50, 1),
                    "active_modes": [86, 34, 8],
                },
                "terrain": {
                    "level_counts": [[65, 0, 0], [13 - crossed, crossed, 0]]
                    + [[13, 0, 0]] * 3
                    + [[11, 0, 0]],
                    "crossings": [[0, 0, 0], [crossed, 0, 0]] + [[0, 0, 0]] * 4,
                    "failures": [[0, 0, 0], [update // 10, 0, 0]] + [[0, 0, 0]] * 4,
                    "maneuver_command_steps": phases,
                },
            }
        )
    log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    result = inspect.inspect_run(tmp_path, 100, expected_hash.upper())
    assert result["checkpoint_sha256"] == expected_hash
    assert result["verified_transitions"] == 307_200
    assert result["verified_terrain_courses"] is None
    assert result["first_maneuver_update"]["ramp"] == {
        "stop": 40,
        "first_turn": 42,
        "second_turn": None,
        "resumed": None,
    }
    assert result["maneuver_command_steps"]["ramp"] == {
        "stop": 20,
        "first_turn": 9,
        "second_turn": 0,
        "resumed": 0,
    }
    assert result["terrain_curriculum"]["ramp"] == {
        "first_crossing_update": 60,
        "first_above_entry_update": 60,
        "level_counts": [12, 1, 0],
        "crossings": [1, 0, 0],
        "failures": [10, 0, 0],
    }
    assert result["terrain_curriculum"]["rubble"]["first_crossing_update"] is None
    assert "obstacle_speed" not in result
    with pytest.raises(ValueError, match="SHA-256 differs"):
        inspect.inspect_run(tmp_path, 100, "0" * 64)

    baseline = tmp_path / "baseline.json"
    legacy = deepcopy(config)
    for section, fields in inspect.LEGACY_DEFAULTS.items():
        for field in fields:
            legacy[section].pop(field, None)
    baseline.write_text(json.dumps(legacy), encoding="utf-8")
    (tmp_path / "config.json").write_text(json.dumps(legacy), encoding="utf-8")
    assert inspect.inspect_run(tmp_path, 100, expected_hash) == result
    for ablation, (section, key, value) in inspect.ABLATIONS.items():
        candidate = deepcopy(config)
        candidate["training"]["iterations"] = 800
        candidate[section][key] = value
        variant_rows = deepcopy(rows)
        if ablation == "no-sagittal":
            candidate[section].pop(key)
        if ablation == "no-maneuvers":
            for variant_row in variant_rows:
                variant_row["terrain"].pop("maneuver_command_steps")
        (tmp_path / "config.json").write_text(json.dumps(candidate), encoding="utf-8")
        log.write_text("".join(json.dumps(row) + "\n" for row in variant_rows), encoding="utf-8")
        options = {"ablation": ablation, "baseline_config": baseline}
        result = inspect.inspect_run(tmp_path, 100, expected_hash, **options)
        assert result["ablation"] == ablation
        if ablation == "no-maneuvers":
            assert all(
                not any(counts.values()) for counts in result["maneuver_command_steps"].values()
            )
        candidate["environment"]["directional_progress"] = 0.99
        (tmp_path / "config.json").write_text(json.dumps(candidate), encoding="utf-8")
        with pytest.raises(ValueError, match="directional_progress"):
            inspect.inspect_run(tmp_path, 100, expected_hash, **options)
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    candidate = deepcopy(config)
    candidate["training"].update(num_envs=1024, iterations=300)
    candidate["ppo"]["minibatch_size"] = 4096
    (tmp_path / "config.json").write_text(json.dumps(candidate), encoding="utf-8")
    batch_rows = deepcopy(rows)
    for batch_row in batch_rows:
        batch_row["transitions"] *= 8
        batch_row["height_scan_noise"]["active_modes"] = [688, 272, 64]
        batch_row["terrain"]["level_counts"][0][0] += 896
        batch_row["command_step_counts"] = dict.fromkeys(inspect.COMMAND_MODES, 0)
        batch_row["command_step_counts"].update(stop=100, forward=24_476)
    log.write_text("".join(json.dumps(row) + "\n" for row in batch_rows), encoding="utf-8")
    options = {"batch_minibatch_size": 4096, "baseline_config": baseline}
    batch = inspect.inspect_run(tmp_path, 100, expected_hash, **options)
    assert batch["verified_transitions"] == 2_457_600
    assert batch["command_step_counts"]["forward"] == 2_447_600
    assert batch["training_seed"] == 1
    candidate["training"]["seed"] = 2
    (tmp_path / "config.json").write_text(json.dumps(candidate), encoding="utf-8")
    assert (
        inspect.inspect_run(tmp_path, 100, expected_hash, seed=2, **options)["training_seed"] == 2
    )
    with pytest.raises(ValueError, match="prescribed training budget"):
        inspect.inspect_run(tmp_path, 100, expected_hash, seed=3, **options)
    candidate["training"]["seed"] = 1
    (tmp_path / "config.json").write_text(json.dumps(candidate), encoding="utf-8")
    with pytest.raises(ValueError, match="minibatch_size"):
        inspect.inspect_run(tmp_path, 100, baseline_config=baseline, batch_minibatch_size=1024)
    candidate["terrain"]["downhill_fraction"] = 0.25
    (tmp_path / "config.json").write_text(json.dumps(candidate), encoding="utf-8")
    with pytest.raises(ValueError, match="downhill_fraction"):
        inspect.inspect_run(tmp_path, 100, **options)
    candidate["terrain"].pop("downhill_fraction")
    candidate["terrain"]["stair_rises_m"][0] = 0.030
    (tmp_path / "config.json").write_text(json.dumps(candidate), encoding="utf-8")
    with pytest.raises(ValueError, match="stair_rises_m"):
        inspect.inspect_run(tmp_path, 100, **options)
    candidate["terrain"]["stair_rises_m"][0] = recipe["terrain"]["stair_rises_m"][0]
    (tmp_path / "config.json").write_text(json.dumps(candidate), encoding="utf-8")
    batch_rows[35]["command_step_counts"]["forward"] -= 1
    log.write_text("".join(json.dumps(row) + "\n" for row in batch_rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid command step counts at update 36"):
        inspect.inspect_run(tmp_path, 100, **options)
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    for update, record in enumerate(rows, 1):
        terrain = record["terrain"]
        crossings = int(update >= 75)
        failures = update // 20
        terrain["crossings"][3][0] = crossings
        terrain["failures"][3][0] = failures
        terrain["obstacle_layouts"] = {
            "crossings": [[crossings, 0, 0], [0, 0, 0], [0, 0, 0]],
            "failures": [[0, 0, 0], [failures, 0, 0], [0, 0, 0]],
            "route_exits": [[0, 0, 0], [failures, 0, 0], [0, 0, 0]],
        }
        terrain["obstacle_speed"] = {
            "speeds_m_s": [0.34, 0.5, 0.75],
            "crossings": [[0, 0, 0], [0, 0, 0], [crossings, 0, 0]],
            "failures": [[failures, 0, 0], [0, 0, 0], [0, 0, 0]],
            "lane_exits": [[failures, 0, 0], [0, 0, 0], [0, 0, 0]],
            "command_steps": [100, 75, 50],
        }
    log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    result = inspect.inspect_run(tmp_path, 100)
    assert result["obstacle_layouts"]["layout_ids"] == [0, 1, 2]
    assert result["obstacle_layouts"]["first_crossing_update"] == [75, None, None]
    assert result["obstacle_speed"]["first_crossing_update"] == [None, None, 75]
    assert result["obstacle_speed"]["cumulative_command_steps"] == [10_000, 7_500, 5_000]
    assert result["obstacle_speed"]["lane_exits"][0] == [5, 0, 0]

    broken = rows[99]["terrain"]["obstacle_layouts"]["crossings"]
    broken[0][0] = 0
    log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Obstacle crossings breakdown differs"):
        inspect.inspect_run(tmp_path, 100)
    broken[0][0] = 1

    rows[60]["terrain"]["crossings"][1][0] = 0
    log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Cumulative ramp events decreased at update 61"):
        inspect.inspect_run(tmp_path, 100)
