# Go2 Stride

Unitree Go2 locomotion training in Genesis World and sim2sim verification in MuJoCo. See [GOAL.md](GOAL.md) for project objectives and acceptance criteria.

Run configurations, measurements, and results are in [docs/experiments](docs/experiments/). Source papers, method comparisons, and their implications for Go2 are in [docs/research](docs/research/README.md).

## Try the Demo

With GitHub CLI signed in to the repository, start the four-terrain running demo on a desktop with `uv run --locked python tools/demo.py --preset four-layout-run`. Hold `W` to move forward and press `1`–`4` to select a forward speed. [Gait and terrain validation](docs/experiments/flat-running-speed-gears.md)

Run `uv run python tools/demo.py --list` from the repository root to see the available checkpoints. The default preset is `forward-stop`. Presets and generated scenes are reused from the Go2 Stride cache. For a local policy use `--checkpoint /path/to/policy.pt`. [GitHub CLI](https://cli.github.com/)

Use Tab or gamepad Y to cycle through flat ground, ramp, stairs, and obstacles. Set the first scene with `--terrain`, or use `--split held-out` for an independent display scene. The terminal prints the current checkpoint source and controls. [Full control mapping](#live-driving-in-mujoco)

Add `--session-dir runs/my-demo` to save the applied commands and measured velocities, the checkpoint, and scene settings. Replay a session into `runs/my-demo/replay` with `uv run python tools/demo.py --replay runs/my-demo`. Replay can run offline once the Menagerie assets are cached. Each reset or terrain switch starts a separate episode; replay retains every recorded command, including those after a fall. Each episode produces an MP4, a velocity CSV, and a `*-feet.csv` with FL/FR/RL/RR world centers and contacts at the same control timestamps. The `metrics.json` entry links both CSVs and records the actual generated `scenario`, with `protocol: custom`, and the existing `route_completed` observation. Stairs and obstacles also include `obstacle_clearance` as described below. A route not completed during free driving is an observation, not an operator failure. On headless Linux set `MUJOCO_GL=egl`. Use `--no-video` to export both CSVs and metrics without rendering.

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

Pass `--scene` to use a different Go2 MJCF scene and `--schedule` to supply a JSON list of segments. Each segment has `duration_s`, `vx_m_s`, `vy_m_s`, and `wz_rad_s` fields. The three commands are in the body frame, with forward, left, and positive rotation about the body's +Z axis. The lateral and yaw limits are ±0.5 m/s and ±1.5 rad/s. Reverse is bounded at −1.0 m/s, and the checkpoint sets the forward limit. Each segment duration must be a multiple of the checkpoint's control period. The evaluator records the commanded and measured velocities on each control step and reports per-axis RMSE and time to the first fall or end of the run. A torso contact with the terrain or a tilt beyond 60° counts as a fall. Use `--no-stop-on-fall` to record the rest of the run.

A height-aware checkpoint accepts an optional `target_base_height_m` in each segment and defaults to 0.27 m when the field is omitted. The trajectory CSV reports the target and the measured base height above the surface directly below the body. The encoder receives the commanded height after the previous-action field and before any forward probes.

Use `save_policy` from `go2_stride.rl.policy` to write a checkpoint with its network dimensions and control settings. The shared observation functions in `go2_stride.interface` pack the command, body angular velocity, projected gravity, joint position offsets, joint velocities, and previous action in that order. Joint fields use `GO2_JOINT_NAMES`. Training can give the critic additional inputs through `PolicyConfig.critic_obs_size`. When recording an episode timeout in `RolloutBuffer`, evaluate the critic on the final observation before resetting the environment.

### Terrain scenarios and foot trajectories

Generate `flat`, `ramp`, `stairs`, `obstacles`, `rough` (continuous seeded undulations), or `rubble` (irregular blocks with depressions and gaps) from the pinned Go2 model. Each scene directory includes the model assets, resolved terrain parameters and seed, and a regular and an extreme command sequence. Use `--split rough-development` for the 120 mm stairs, up to 130 mm obstacles and rough courses. Reserve `--split rough-held-out` for final validation. It uses a separate seed and different ramp, stair, obstacle and roughness dimensions. Use `--split held-out` to replay the earlier lower-difficulty protocol. `--seed` and `--parameters` allow additional procedural cases. Pass `--parameters` a JSON file containing overrides for the fields of `TerrainParameters`.

```bash
uv run go2-mujoco-terrain stairs /tmp/go2-heldout-stairs --split held-out
MUJOCO_GL=egl uv run go2-mujoco-eval /path/to/policy.pt --terrain-dir /tmp/go2-heldout-stairs --protocol regular --metrics-out /tmp/go2-stairs-metrics.json --trajectory-out /tmp/go2-stairs-tracking.csv --foot-trajectory-out /tmp/go2-stairs-feet.csv --video-out /tmp/go2-stairs.mp4
```

The reported route is complete when the base reaches the forward finish position while staying inside the scene's lateral bounds. The result also records survival, falls, and tracking error. `--protocol extreme` holds a maximum forward command before applying full combined input. The foot CSV records each collision sphere's world position and contact with another object at the same control timestamps as the velocity CSV. Video export and its integration test use FFmpeg and an off-screen OpenGL context. On Ubuntu, install `ffmpeg libegl1 libegl-mesa0 libgl1-mesa-dri libopengl0` for headless rendering.

For generated stairs or obstacles, `obstacle_clearance.last_obstacle_far_x_m` gives the furthest tread or obstacle edge along world +X. For stairs this is where the landing begins. The `first_all_feet_clear_s` field records the first control sample at which every foot sphere's trailing edge is strictly beyond that edge. It is `null` if no sample meets the criterion. Read it alongside `route_completed` and `fell`.

Add `--track-obstacle-contact` to include `first_obstacle_contact` in the JSON metrics. The evaluator checks the starting pose and each physics step (2 ms for the pinned Go2 scene) for zero or negative separation between the robot and a world geometry whose name starts with `stride_`. The record gives the simulation time, the terrain geometry, and the robot body and geometry. The value is `null` if the robot never touched a named piece of terrain. For a pre-contact comparison, use only foot CSV rows with timestamps strictly before the recorded time.

## Live driving in MuJoCo

Use a desktop session with OpenGL. The same checkpoint, joint controller, and three-axis command limits apply in the live viewer and fixed evaluation.

```bash
uv run go2-mujoco-teleop /path/to/policy.pt --terrain-dir /tmp/go2-flat --terrain-dir /tmp/go2-heldout-stairs --trace-out /tmp/go2-drive.jsonl
```

Generate each terrain directory with `go2-mujoco-terrain`. Omit both directories to start on the default flat scene. The terminal displays the active terrain, commanded and measured `(vx, vy, wz)`, fall status, and reset count. The trace records the command passed to the policy and the resulting measured state on each step.

| Input | Keyboard | Gamepad |
| --- | --- | --- |
| Forward / back and left / right | Hold W/S and A/D | Left stick |
| Select a forward speed | 1/2/3 (0.35/0.60/1.00 m/s), 4 with a faster checkpoint | Left/right bumper to shift down/up |
| Turn left / right | Hold Q/E | Right stick left / right |
| Reduce speed | Hold Shift while driving | Move the sticks closer to center |
| Zero the command | Hold Space | Hold A |
| Crouch with a height-aware checkpoint | Hold C, release to stand | Hold B, release to stand |
| Reset to standing | R | X |
| Switch among the specified terrains | Tab | Y |
| Exit | Escape | Close the viewer |

The viewer starts in gear 3. Gears set the forward command only. Shift gives the precision command on each keyboard axis. The three axes can be used simultaneously. Held keyboard movement keys take precedence over the sticks. The gamepad steers when those keys are released. Choose another controller slot with `--gamepad 2`.

To package an experimental reverse-action blend, use two stateless proprioceptive Go2 checkpoints with the same control settings. The resulting file contains both actors and can be opened directly by the evaluation command and the live viewer.

```bash
uv run --locked python -m go2_stride.mujoco.policy terrain.pt reverse.pt reverse-blend.pt
uv run --locked go2-mujoco-eval reverse-blend.pt --trajectory-out replay.csv
uv run --locked go2-mujoco-teleop reverse-blend.pt
```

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

Choose a new output directory for each run. The trainer records the effective settings and model comparison in `config.json`, training metrics in `training.jsonl`, and checkpoints as `policy-NNNN.pt`. An optional TOML file passed to `--config` can override the `[training]`, `[environment]`, `[control]`, `[policy]`, and `[ppo]` settings.

Set `[control.observation_scales]` to enable fixed scaling in Genesis and MuJoCo. The following
multipliers follow the [Genesis Go2 training example](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/examples/locomotion/go2_train.py).

```toml
[control.observation_scales]
command = [2.0, 2.0, 0.25]
ang_vel = 0.25
dof_pos = 1.0
dof_vel = 0.05
lin_vel = 2.0

[policy]
hidden_sizes = [256, 128, 64]
normalize_observations = true
```

`lin_vel` applies to the critic's privileged base velocity. Optional running normalization keeps
separate actor and critic statistics and updates them after each PPO rollout and optimization.
MuJoCo uses the statistics saved in the checkpoint. Historical checkpoints load with identity
scaling and running normalization disabled. Keep the checkpoint's observation settings when
resuming training.

For slopes, stairs and obstacles, add the `[terrain]` settings from `configs/rough-terrain-curriculum.toml` and start from a walking checkpoint. The command below loads the published flat-ground policy from the extracted [flat-ground release](https://github.com/Mtrya/go2-stride/releases/tag/flat-ground-walking).

For a #126-series scaled checkpoint, `configs/rough-terrain-curriculum.toml` (and the other pre-scaling terrain configs) will not work: `go2-genesis-train --init-policy` requires the checkpoint's observation scales and actor settings to match the config exactly. Use `configs/rough-terrain-scaled-curriculum.toml`, which inherits them from the published scaled flat-ground weights while keeping the established terrain course. Verify any candidate first with `uv run --locked python tools/check_init_policy.py <config> <checkpoint.pt>`; see [tools/README.md](tools/README.md). The command distribution and reward settings for the next terrain training run are still a #26 decision.

```bash
uv run --locked --extra genesis go2-genesis-train --device cuda --config configs/rough-terrain-curriculum.toml --init-policy /path/to/retain-forward/policy-0200.pt --output /tmp/go2-rough
```

The training log reports crossings and failures by terrain and level. See the [complex-terrain experiment record](docs/experiments/rough-terrain-curriculum.md) for the initial course schedule and CPU check.


### Height commands and rough terrain in Genesis

`configs/rough-terrain-height-control.toml` configures a pure-proprioceptive actor with a 2.0 m/s forward limit, 0.16–0.30 m base-height targets, and both types of rough terrain. Run a short check on a Colab GPU to generate a checkpoint and the exact terrain recipes. Download that checkpoint and open it in the six-terrain demo.

```bash
uv run --locked --extra genesis go2-genesis-train --config configs/rough-terrain-height-control.toml --device cuda --num-envs 8 --iterations 1 --rollout-steps 4 --output /tmp/go2-height-smoke
uv run --locked python tools/demo.py --checkpoint /tmp/go2-height-smoke/policy-0001.pt --terrain rough --split rough-development
```

Genesis records the seed and parameters for every training course in `config.json`. Use the corresponding terrain name, seed and parameter overrides with `go2-mujoco-terrain` to replay that geometry. Genesis uses a single height field for all rough lanes. MuJoCo rotates the height field so the two simulators split cells along the same diagonal. [Genesis terrain](https://genesis-world.readthedocs.io/en/latest/user_guide/physics/terrain.html) · [MuJoCo height fields](https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-hfield)


For the streaming control comparison, add `--actor-history ssm --history-size 96` to a proprioceptive training command. The Actor keeps a 96-value recurrent state, updates its diagonal dynamics per control step, and resets state at episode boundaries. Genesis PPO and MuJoCo use the same update. [Input-dependent state-space discretization](https://arxiv.org/html/2312.00752#S3.SS2)

## Forward terrain height observations

The forward-height experiment appends 12 ideal terrain readings to the 45 proprioceptive observations. Each probe specifies a forward and left offset in meters from the Go2 base. Both simulators rotate these offsets by the base heading and measure the vertical distance down from the base to the terrain. MuJoCo casts rays against the static collision geometry, so custom scenes need terrain collision groups separate from the robot and visual geometry. The checkpoint stores the probe positions and loads through the usual MuJoCo evaluator or live viewer. The standard proprioceptive configurations have an empty probe list.

Use a regular grid to cover the terrain ahead of and underneath the robot. In a Genesis training configuration, replace the explicit probe list with these policy settings. The first two encoder sizes are convolution channels. The last size is the terrain feature width concatenated with proprioception before the stateless actor or GRU.

```toml
[policy]
forward_height_grid_m = { x = [-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1], y = [-0.45, -0.35, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25, 0.35, 0.45] }
forward_height_encoder = "cnn"
forward_height_encoder_sizes = [8, 16, 24]
```

Each grid row holds one forward offset, with lateral offsets ordered from right to left. After training, use the resulting checkpoint with `go2-mujoco-eval`, `go2-mujoco-teleop`, or `tools/demo.py --checkpoint`.

To train with unreliable terrain measurements, add these entries to a terrain configuration
that already uses forward height probes.

```toml
[environment]
terrain_entry_max_wait_s = 0.9
terrain_entry_max_offset_m = 0.10

[environment.height_scan_noise]
nominal_std_m = 0.01
position_std_m = 0.08
large_std_m = 0.12
ramp_updates = 50
```

The 60%, 30%, and 10% modes approximate nominal measurements, map drift, and
missing terrain information. The drift mode shifts the entire scan by one fixed
horizontal offset per episode. Height noise is resampled per control step.
Wait and spawn offsets vary by episode on stair, obstacle, rough, and rubble courses.
The critic and MuJoCo inference keep clean scans.

```bash
uv run --locked --extra genesis go2-genesis-train --device cpu --num-envs 4 --rollout-steps 8 --iterations 1 --config configs/rough-terrain-forward-height.toml --output /tmp/go2-forward-height-smoke
uv run --locked go2-mujoco-eval /tmp/go2-forward-height-smoke/policy-0001.pt
```

For a matched experiment, start both arms from the same proprioceptive window checkpoint. Use
`--init-policy CHECKPOINT --actor-history window --history-size 6` for both arms, with the
checkpoint's actual window length. In the forward-height arm, use the forward-height configuration
and add `--init-forward-height`. The new probe weights start at zero in both actor and critic.

The optional Genesis integration test compares readings on flat ground and at a stair approach with the same body roll and heading in both simulators. [MuJoCo ray casting API](https://mujoco.readthedocs.io/en/latest/APIreference/APIfunctions.html#mj-ray)
