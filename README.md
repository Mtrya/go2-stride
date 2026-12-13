# Go2 Stride

Train a Unitree Go2 quadruped controller from scratch with self-implemented PPO in **Genesis World**, then run the exact same checkpoint zero-shot in **MuJoCo** — both in a fixed 21-case acceptance suite and an interactive keyboard/gamepad teleop viewer.

[Technical report (中文)](docs/technical-report.md) · [Controls](#live-teleoperation) · [Experiments](docs/experiments/README.md) · [Configs](configs/README.md) · [Evaluation](tools/README.md#run-the-mujoco-acceptance-suite) · [Training options](docs/training.md)

![Default perceptive 0400 sprinting at 2.8 m/s in MuJoCo with four-foot contact trace](docs/assets/0400-sprint.png)

## Published Policies

| Preset | Command | Sensors | Highlights & Trade-offs |
| --- | --- | --- | --- |
| **`perceptive` (default, `7200`)** | `uv run --locked go2-demo` | Proprioception + 16 × 10 forward height grid | Zero-teacher clean-curriculum policy: level upright standing (`-97%` calf-angle gap), `24%` flight-phase sprint (`2.85 m/s`), `19/20` five-speed demo traversal, `24/25` independent adversarial stress test (`stairs-down-2.0`, `obstacles-up-1.5`, `rough-up-1.8`). Original-contact acceptance: `18/22` dev, `15/21` held-out. |
| **`perceptive-rough-0400`** | `uv run --locked go2-demo --policy perceptive-rough-0400` | Proprioception + 16 × 10 forward height grid | Earlier perceptive baseline preserved for comparison: highest original-contact acceptance score (`20/21` dev, `17/21` held-out) and `24/24` zero-fall on demo stairs/rough/rubble, with slight hind-leg squat at rest. |
| **`proprioceptive` (`v3`)** | `uv run --locked go2-demo --policy proprioceptive` | Proprioception only | Frozen pure-proprioceptive baseline (`11/21` dev, `8/21` held-out): standing, walk-to-trot, crouch (`6.2 mm` RMSE), ramp/rough, high-speed turns, and `2.8 m/s` sprint-stop. |

## Try the current policy

Run on a desktop with the [GitHub CLI](https://cli.github.com/) installed:

```sh
uv run --locked go2-demo
```

The first launch fetches the recommended policy from a GitHub release and verifies its SHA-256; later launches reuse the cached checkpoint and scenes. The terminal prints the policy's source, digest, command limits, and controls before the MuJoCo viewer opens. Common switches:

```sh
uv run --locked go2-demo --policy perceptive-rough-0400 # earlier 0400 perceptive baseline
uv run --locked go2-demo --policy proprioceptive        # pure-proprioceptive v3 baseline
uv run --locked go2-demo --policy perceptive --terrain rough
uv run --locked go2-demo --terrain stairs               # climb, cross the platform and descend
uv run --locked go2-demo --terrain stairs --stair-exit drop
uv run --locked go2-demo --list                         # available policies and scenes
```

With no arguments, the demo selects the newest GitHub Release carrying a `go2-demo.json` marker. If it cannot check GitHub, it uses the last resolved release or, on a machine without that record, the pinned `default` in [demo_presets.toml](src/go2_stride/demo_presets.toml). Offline use requires the selected checkpoint and robot assets to be cached. Run `uv run --locked go2-demo --policy perceptive --smoke-steps 20` online to prepare the current pinned checkpoint.

`--policy perceptive` and the pinned fallback both select [perceptive-clean-7200](https://github.com/Mtrya/go2-stride/releases/tag/go2-570-local-rerun). Use `--policy perceptive-rough-0400` for the earlier `0400` perceptive baseline, or `--checkpoint /path/to/policy.pt` for a local checkpoint. Save a live session with `--record runs/my-demo` and replay it offline with the following command.

```sh
uv run --locked go2-demo --replay runs/my-demo --no-video
```

On a headless machine, `--smoke-steps 20` runs a short real-simulation check instead of opening the viewer.

The live stairs scene uses the stepped descent from the straight-through test. Choose `--stair-exit drop` for the original platform edge. In [third-gear trials](docs/experiments/third-gear-cruise.md), the same policy cleared the stepped exit twice and fell at the 480 mm drop both times.

To reduce foot trapping, new demos join the highest tread to the landing and extend each lower tread under its higher neighbour. The visible profile and clearance line stay fixed. In `rough` and `rubble` scenes, the four feet use a 5 ms contact time constant throughout the scene, including the approach. This can change foot slip at entry. [Paired replays and contact measurements](docs/experiments/demo-contacts.md)

Use `go2-demo --original-contacts` for separate stair boxes and 20 ms foot contacts. The earlier `--continuous-stair-top` option joins only the landing and highest tread. Replays use the settings stored at recording time. The acceptance suite and `go2-mujoco-terrain` keep their original defaults.

Drive with `W/S` (forward), `A/D` (lateral), `Q/E` (turn), `1`–`4` (forward gears), `Shift` (precision), `Space` (stop), `C` (crouch when supported), `R` (reset), and `Tab` (cycle terrain), or a gamepad. The full mapping is in [Live teleoperation](#live-teleoperation).

## What the policies do today

Both policies use a fixed 21-case MuJoCo acceptance suite covering four-foot standing, speed and height tracking, terrain traversal, and high-speed command changes ([suite entry](tools/README.md#run-the-mujoco-acceptance-suite), [original 17-case baseline](docs/experiments/acceptance-baseline.md)).

- **Proprioceptive core** (commands, IMU, joint state, previous action; the critic may use privileged state): `--policy proprioceptive` loads the frozen v3 baseline from `go2-556-proprio-v3/policy-1600.pt`. It passes true four-foot standing, walk to diagonal trot, running with stop, stops after lateral and yaw motion, ramp and continuous rough-terrain routes, and the two high-speed turning cases — 11/21 development cases (9/17 in the original subset). Its height command range is 0.20–0.32 m; crouching reaches a 6.2 mm height RMSE, while the complete height case still fails low-posture walking speed. Reverse and combined-command tracking, high stairs, obstacles, rubble, forward pushes and low friction remain limited. The forward command limit is 2.8 m/s. [Entry verification and raw results](docs/experiments/proprioceptive-demo-v3.md)
- **Perceptive core** uses a CNN to encode a 16 × 10 grid of forward heights. The pinned 0400 policy accepts forward commands up to 2.8 m/s and height targets from 0.16 to 0.32 m. It passed 19/21 development cases in the [original evaluation](docs/experiments/perceptive-final-local-rerun.md) and 20/21 in a [Linux replay](docs/experiments/perceptive-terrain-hardening.md). Both reported 17/21 held-out. Stopping on the obstacle platform remains difficult. These scores use the original contact settings. [Pre-contact foot placement on rough terrain](docs/experiments/rough-preview-causal.md)

The [project goals](GOAL.md) also cover gait quality and response to changing commands. At low speed the front feet can slide even when the body tracks the commanded speed. [Foot trajectories and low-speed video](docs/experiments/crossing-action-reference.md)

## Method

- **One shared interface.** `go2_stride.interface` packs the command, body angular velocity, projected gravity, joint positions and velocities, and the previous action in a fixed order for both simulators, with shared control limits and observation scales. Both paths read the control settings saved with each checkpoint.
- **Self-implemented PPO.** Sampling, GAE-style advantage estimation, and the clipped-update loop live in `go2_stride.rl`; no RL framework is used.
- **Terrain curriculum in Genesis.** Courses span flat ground, ramps, stairs, discrete obstacles, continuous undulations, and blocky rubble, with per-level promotion and failure logging. MuJoCo evaluates fixed courses with recorded seeds and parameters.
- **Perceptive forward-height sensing.** The perceptive actor reads terrain height at a grid of points ahead of the base through an independent encoder, which lets it adjust foot placement before contact.
- **MuJoCo sim2sim verification.** Fixed-sequence evaluation, an interactive viewer, and procedural terrain generation with development, exploration, and held-out splits; the held-out splits are reserved for final validation and are never used for tuning.

## Research tracks

- **Streaming control.** An [early GRU experiment](docs/experiments/multiaxis-history-comparison.md) found a steady-speed benefit. In the [full-command study](docs/experiments/exploration1-streaming-state.md), the state-space policy used older history, but none of eight paired events met the threshold for better tracking over the next half second.
- **Pre-contact motion.** On [120 mm stairs](docs/experiments/stair-preview.md), changing a single height observation changed how far the first foot reached in all six trials. The extra reach did not improve summit counts. On [seven rubble layouts](docs/experiments/rough-preview-causal.md), the effect of masking the entire scan sequence depended on the contact model.

## Install

This repository uses [uv](https://docs.astral.sh/uv/) with Python 3.13.

```sh
uv sync --locked
```

The MuJoCo entry points use the official Unitree Go2 MJCF model from [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie), pinned to one commit and fetched into `~/.cache/go2-stride` on first use (override with `GO2_STRIDE_CACHE_DIR`). On Ubuntu, headless rendering needs `ffmpeg libegl1 libegl-mesa0 libgl1-mesa-dri libopengl0`; set `MUJOCO_GL=egl` without a desktop session.

## Verify

```sh
uv run --locked go2-mujoco-smoke --steps 500   # 1 s standing, no policy
uv run --locked ruff check .
uv run --locked pytest -q
```

## Train (Genesis)

GPU training runs on a CUDA runtime such as Colab; a CPU smoke test checks the full train-and-evaluate path locally:

```sh
uv sync --locked --extra genesis
uv run --locked --extra genesis go2-genesis-train --device cuda --output /tmp/go2-run
uv run --locked --extra genesis go2-genesis-train --device cpu --num-envs 2 \
  --rollout-steps 8 --iterations 1 --output /tmp/go2-smoke
uv run --locked go2-mujoco-eval /tmp/go2-smoke/policy-0001.pt
```

Each run records its effective settings in `config.json`, metrics in `training.jsonl`, and checkpoints as `policy-NNNN.pt`. A TOML file passed to `--config` overrides the training, environment, control, policy, and PPO settings; the terrain and perceptive curricula start from published checkpoints with `--init-policy` (validate first with `tools/check_init_policy.py`, see [tools/README.md](tools/README.md)). Recurrent actors (GRU/SSM) and sliding-window history are available via `--actor-history`.

See [Genesis training options](docs/training.md) for posture, speed coverage, ramp exits, stair outcomes and the height curriculum.

## Evaluate in MuJoCo

```sh
uv run --locked go2-mujoco-eval policy.pt \
  --metrics-out metrics.json --trajectory-out trajectory.csv
```

The default sequence starts from rest, changes speed, combines forward, lateral, and turning commands, and returns to rest; commands are bounded at ±0.5 m/s lateral, ±1.5 rad/s yaw, −1.0 m/s reverse, and the checkpoint's forward limit. `--schedule` accepts a JSON list of `{duration_s, vx_m_s, vy_m_s, wz_rad_s, target_base_height_m}` segments; durations must be multiples of the control period. The evaluator reports per-axis RMSE, fall time, and foot trajectories; a torso contact or a tilt beyond 60° counts as a fall.

Procedural terrains come with fixed development and held-out splits:

```sh
uv run --locked go2-mujoco-terrain stairs /tmp/go2-stairs --split held-out
uv run --locked go2-mujoco-eval policy.pt --terrain-dir /tmp/go2-stairs \
  --metrics-out /tmp/stairs-metrics.json --trajectory-out /tmp/stairs-speed.csv \
  --foot-trajectory-out /tmp/stairs-feet.csv --video-out /tmp/stairs.mp4
```

`--split held-out` and `--split rough-held-out` are reserved for final validation; use the development splits for iteration. Route completion requires reaching the finish within the lateral bounds, and stairs/obstacles additionally require all four feet clear of the last obstacle edge.

## Live teleoperation

```sh
uv run --locked go2-mujoco-teleop policy.pt \
  --terrain-dir /tmp/go2-flat --terrain-dir /tmp/go2-stairs --trace-out /tmp/drive.jsonl
```

Omit the terrain directories to start on the default flat scene, or let `go2-demo` assemble them. The terminal shows the active terrain, commanded and measured `(vx, vy, wz)`, fall status, and resets.

Both `--trace-out` and `go2-demo --record` save each control tick's commands and measurements, along with the selected forward gear, whether keyboard direction keys were held, and the sampled gamepad sticks and buttons. In the JSONL trace, `input.gamepad_slot` uses the same 1–16 numbering as `--gamepad`, and `input.gamepad` is `null` when GLFW provides no gamepad state for that slot. The first control tick after a terrain switch includes a `scene_switch` field with the triggering `tab` and `gamepad_y` button states. Session replay uses the recorded commands and can read traces made before the input fields were added.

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

## Documentation

- [docs/technical-report.md](docs/technical-report.md) — full technical report (system architecture, sim2sim results, research tracks, and engineering lessons)
- [docs/experiments/README.md](docs/experiments/README.md) — curated index of milestone experiments and reproducible records
- [configs/README.md](configs/README.md) — canonical training configs for published policies and ablations
- [docs/research/README.md](docs/research/README.md) — primary-source literature notes by research question
- [tools/README.md](tools/README.md) — acceptance suite, paired pre-contact comparison, push-recovery scoring, and analysis tools
- [GOAL.md](GOAL.md) — project deliverables and acceptance criteria
- [Releases](https://github.com/Mtrya/go2-stride/releases) — published weights (with SHA-256), configs, logs, and videos for every experiment
