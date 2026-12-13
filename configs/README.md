# Training Configurations

Use these TOML files with `uv run --locked --extra genesis go2-genesis-train --config <file>`. For option semantics, see [docs/training.md](../docs/training.md).

## Canonical Public Configs

| Config | Purpose |
| --- | --- |
| [perceptive-v2-stage-c-flight-085.toml](perceptive-v2-stage-c-flight-085.toml) | Training recipe for the default published perceptive policy (`0400`, `action_scale_rad = 0.85`). |
| [perceptive-final-continuation.toml](perceptive-final-continuation.toml) | Zero-teacher clean-curriculum continuation (`obstacle_fixed_max_fraction = 0`, `dof_acc = 0.01`, wide terrain speeds `0.35–1.20 m/s`, `Kp/Kd ±10%` DR, upright standing posture). |
| [perceptive-final-layouts.toml](perceptive-final-layouts.toml) | Final 8-layout rubble generalization run producing `perceptive-clean-7200`. |
| [proprio-v3-stage-a.toml](proprio-v3-stage-a.toml) / [proprio-v3-stage-b.toml](proprio-v3-stage-b.toml) | Two-stage curriculum for the frozen pure-proprioceptive baseline (`proprioceptive-v3`). |
| [exploration1-proprio-none.toml](exploration1-proprio-none.toml) / [exploration1-proprio-window.toml](exploration1-proprio-window.toml) / [exploration1-proprio-ssm.toml](exploration1-proprio-ssm.toml) | Matched-budget streaming-state comparison (stateless vs 4-frame window vs SSM). |

All other TOML files in this directory are preserved as exact reproducible inputs linked from historical records in [docs/experiments/](../docs/experiments/README.md).
