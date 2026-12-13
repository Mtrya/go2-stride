# Training Configurations

Use these TOML files with `uv run --locked --extra genesis go2-genesis-train --config <file>`. For option semantics, see [docs/training.md](../docs/training.md).

## Default Perceptive Policy (`perceptive-clean-7200`)

Reproduced cleanly in three zero-teacher stages without frozen normalizers or reward patches:

| Stage | Config | Iterations | Role |
| --- | --- | ---: | --- |
| 1. From scratch | [perceptive-automatic-stairs.toml](perceptive-automatic-stairs.toml) | 3,200 | Full-speed perceptive training with automatic stair curriculum (`stair_fixed_max_fraction = 0.0`), wide terrain speeds (`0.35–1.20 m/s`), `Kp/Kd ±10%` DR, and upright standing posture (`stand_nominal_pose = 0.30`). |
| 2. Continuation | [perceptive-final-continuation.toml](perceptive-final-continuation.toml) | +2,400 | Unlocks automatic obstacle curriculum (`obstacle_fixed_max_fraction = 0.0`) and `dof_acc = 0.01`. |
| 3. Layout generalization | [perceptive-final-layouts.toml](perceptive-final-layouts.toml) | +2,400 | Expands rubble layouts (`rubble_layouts_per_level = 8`); checkpoint `7200` is published as `perceptive-clean-7200`. |

## Baselines & Research Tracks

| Config | Purpose |
| --- | --- |
| [proprio-v3-stage-a.toml](proprio-v3-stage-a.toml) / [proprio-v3-stage-b.toml](proprio-v3-stage-b.toml) | Two-stage curriculum for the frozen pure-proprioceptive baseline (`proprioceptive-v3`). |
| [exploration1-proprio-none.toml](exploration1-proprio-none.toml) / [exploration1-proprio-window.toml](exploration1-proprio-window.toml) / [exploration1-proprio-ssm.toml](exploration1-proprio-ssm.toml) | Matched-budget streaming-state comparison (stateless vs 4-frame window vs SSM). |
