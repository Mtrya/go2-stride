# Go2 Stride

Unitree Go2 locomotion training in Genesis World and sim2sim verification in MuJoCo. See [GOAL.md](GOAL.md) for project objectives and acceptance criteria.

## Environment Setup

This repository uses [uv](https://docs.astral.sh/uv/) with Python 3.13.

```bash
uv sync
```

## Unitree Go2 Model Source

The MuJoCo verification entry point uses the official Unitree Go2 MJCF model (`unitree_go2/scene.xml` and `unitree_go2/go2.xml`) from [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie), pinned to commit `79a68d43c43bf2a2b281495be4c0fe7759506db2` (BSD-3-Clause, see upstream `unitree_go2/LICENSE`).

On first run, `go2_stride.assets` performs a sparse checkout of `unitree_go2/` at that exact commit into `~/.cache/go2-stride/` (override with `GO2_STRIDE_CACHE_DIR`).

## Local Verification Commands

Run the headless Unitree Go2 MuJoCo standing smoke check (500 steps = 1.0 s at `dt = 0.002 s`):

```bash
uv run go2-mujoco-smoke --steps 500
```

Run the test suite and linter:

```bash
uv run ruff check .
uv run pytest -v
```

## Evaluate a Go2 Policy in MuJoCo

Run a saved checkpoint on a fixed sequence that starts from rest, changes forward speed, combines forward, lateral, and turning commands, and returns to rest.

```bash
uv run go2-mujoco-eval policy.pt --metrics-out metrics.json --trajectory-out trajectory.csv
```

Pass `--scene` to use a different Go2 MJCF scene and `--schedule` to supply a JSON list of segments. Each segment has `duration_s`, `vx_m_s`, `vy_m_s`, and `wz_rad_s` fields. The three commands are in the body frame, with forward, left, and positive rotation about the body's +Z axis. Their symmetric limits are 1.0 m/s, 0.5 m/s, and 1.5 rad/s. Each segment duration must be a multiple of the checkpoint's control period. The evaluator records the commanded and measured velocities on each control step and reports per-axis RMSE and time to the first fall or end of the run. A torso contact with the terrain or a tilt beyond 60° counts as a fall. Use `--no-stop-on-fall` to record the rest of the run.

Use `save_policy` from `go2_stride.policy` to write a checkpoint with its network dimensions and control settings. The shared observation functions in `go2_stride.interface` pack the command, body angular velocity, projected gravity, joint position offsets, joint velocities, and previous action in that order. Joint fields use `GO2_JOINT_NAMES`. Training can give the critic additional inputs through `PolicyConfig.critic_obs_size`. When recording an episode timeout in `RolloutBuffer`, evaluate the critic on the final observation before resetting the environment.

To record an MP4, add `--video-out /path/to/follow.mp4`. FFmpeg must be on `PATH`. On a headless Linux host with EGL, prefix the command with `MUJOCO_GL=egl`.

## Train on flat ground in Genesis

Install the training extra and run the PPO baseline on a CUDA runtime such as Colab:

```bash
uv sync --locked --extra genesis
uv run --locked --extra genesis go2-genesis-train --device cuda --output /tmp/go2-flat
```

Check the complete training and checkpoint path with two environments and one PPO update on CPU:

```bash
uv run --locked --extra genesis go2-genesis-train --device cpu --num-envs 2 --rollout-steps 8 --iterations 1 --output /tmp/go2-smoke
uv run --locked go2-mujoco-eval /tmp/go2-smoke/policy-0001.pt
```

Choose a new output directory for each run. The trainer records the effective settings and model comparison in `config.json`, training metrics in `training.jsonl`, and checkpoints as `policy-NNNN.pt`. An optional TOML file passed to `--config` can override the `[training]`, `[environment]`, `[control]`, and `[ppo]` settings.
