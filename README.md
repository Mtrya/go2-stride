# Go2 Stride

Reinforcement-learning locomotion for the Unitree Go2. A self-implemented PPO trains policies in Genesis World, and the same checkpoints drive fixed-sequence evaluation and interactive teleoperation in MuJoCo — every result is a sim2sim check of one set of weights. Two policy lines share the whole stack: a purely proprioceptive core, and a perceptive line that fuses forward terrain-height sensing into the same actor.

Project deliverables and acceptance criteria are in [GOAL.md](GOAL.md). Every training and evaluation run is documented with its configuration, measurements, and results in [docs/experiments](docs/experiments/); source papers and method notes are in [docs/research](docs/research/README.md).

## Try the current policy

Run this on a desktop with the GitHub CLI signed in to this repository:

```sh
uv run --locked go2-demo
```

The first launch fetches the current recommended policy from a GitHub release and verifies its SHA-256; later launches reuse the cached checkpoint and scenes. The terminal prints the policy's source, digest, command limits, and controls before the MuJoCo viewer opens. Common switches:

```sh
uv run --locked go2-demo --policy proprioceptive      # the proprioceptive line
uv run --locked go2-demo --policy perceptive --terrain rough
uv run --locked go2-demo --terrain stairs              # climb, cross the platform and descend
uv run --locked go2-demo --terrain stairs --stair-exit drop
uv run --locked go2-demo --list                       # available policies and scenes
```

With no arguments, the demo selects the newest GitHub Release carrying a `go2-demo.json` marker. If it cannot check GitHub, it uses the last resolved release or, on a machine without that record, the pinned `default` in [demo_presets.toml](src/go2_stride/demo_presets.toml). Offline use requires the selected checkpoint and robot assets to be cached. Run `uv run --locked go2-demo --policy perceptive --smoke-steps 20` online to prepare the current pinned checkpoint.

`--policy perceptive` and the pinned fallback both select [0400](https://github.com/Mtrya/go2-stride/releases/tag/go2-570-local-rerun). Use `--policy perceptive-terrain-command` to replay the earlier 0100 policy, or `--checkpoint /path/to/policy.pt` for a local checkpoint. Save a live session with `--record runs/my-demo` and replay it offline with the following command.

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

- **One shared interface.** `go2_stride.interface` packs the command, body angular velocity, projected gravity, joint positions and velocities, and the previous action in a fixed order for both simulators, with shared control limits and observation scales. Training and deployment cannot drift apart.
- **Self-implemented PPO.** Sampling, GAE-style advantage estimation, and the clipped-update loop live in `go2_stride.rl`; no RL framework is used.
- **Terrain curriculum in Genesis.** Courses span flat ground, ramps, stairs, discrete obstacles, continuous undulations, and blocky rubble, with per-level promotion and failure logging; every course's seed and parameters are recorded so MuJoCo can regenerate the same geometry.
- **Perceptive forward-height sensing.** The perceptive actor reads terrain height at a grid of points ahead of the base through an independent encoder, so the actor adjusts foot placement before the first terrain contact rather than reacting to it.
- **MuJoCo sim2sim verification.** Fixed-sequence evaluation, an interactive viewer, and procedural terrain generation with development, exploration, and held-out splits; the held-out splits are reserved for final validation and are never used for tuning.

## Research tracks

- **Streaming control.** At a matched training budget, a 96-dim GRU actor beats both a stateless MLP and a 6-frame sliding window on steady-speed tracking (median error 0.047 vs 0.127 m/s), clears slope and stair courses the window fails, recovers from lateral pushes with the smallest deviation, and runs a control step in ~103 µs on CPU. [Comparison](docs/experiments/multiaxis-history-comparison.md) · [State-of-the-art review](docs/research/streaming-control/state-and-optimization-review.md)
- **Pre-contact causal analysis.** Real-versus-occluded forward probes on the same weights isolate what perception buys before the first terrain contact: front-foot height differences of 28.9 mm (stairs) and 39.0 mm (obstacles) ahead of contact, and a fall on 140 mm stairs that appears only when the probes are occluded. [Analysis](docs/experiments/pre-contact-gait-adjustment.md) · [Perception notes](docs/research/perceptive-locomotion/forward-height-and-fusion.md)

## Install

This repository uses [uv](https://docs.astral.sh/uv/) with Python 3.13.

```sh
uv sync
```

The MuJoCo entry points use the official Unitree Go2 MJCF model from [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie), pinned to one commit and fetched into `~/.cache/go2-stride` on first use (override with `GO2_STRIDE_CACHE_DIR`). On Ubuntu, headless rendering needs `ffmpeg libegl1 libegl-mesa0 libgl1-mesa-dri libopengl0`; set `MUJOCO_GL=egl` without a desktop session.

## Verify

```sh
uv run --locked go2-mujoco-smoke --steps 500   # 1 s standing, no policy
uv run ruff check .
uv run pytest -q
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

For a new policy, add the following settings to its training TOML for a taller
standing posture, a faster forward gear, and downhill practice. Repeat the
three nominal joint targets in the documented FL, FR, RL, RR order. Set the
forward bound in `command_ranges` as well so the trainer samples this gear.

```toml
[control]
nominal_joint_pos_rad = [0, 0.69, -1.38, 0, 0.69, -1.38, 0, 0.69, -1.38, 0, 0.69, -1.38]
standing_spawn_height_m = 0.34
standing_height_target_m = 0.315
base_height_range_m = [0.16, 0.32]
forward_speed_limit_m_s = 2.8

[environment]
command_ranges = [[-1.0, 2.8], [-0.5, 0.5], [-1.5, 1.5]]
sprint_min_forward_m_s = 1.6
sprint_base_height_scale = 0.5
sprint_vertical_velocity_scale = 0.25

[terrain]
downhill_fraction = 0.25
```

The live viewer reads the standing target and forward gear from the checkpoint.
The lower bound includes the fixed acceptance test's 0.16 m command.
The sprint scales apply on flat ground at normal commanded height.
`downhill_fraction` assigns the stated share of eligible ramp and stair
environments to courses that start on top and finish past the bottom edge.

To train the landing after an uphill ramp platform, set
`terrain.ramp_exit_clearance_m = 1.0`. This keeps the platform and its drop,
but moves the training finish to 1 m beyond its far edge (4.85 m on the
development ramp). The default `0.0` keeps the previous uphill finish;
independent downhill routes are unaffected. This is a training setting;
fixed MuJoCo acceptance scenes retain their existing geometry and scoring.

Training crossing speeds can be distributed separately for uphill ramps,
continuous rough ground and rubble. Empty lists (the default) retain the
existing `crossing_speed_m_s`. Nonempty lists assign increasing positive
speeds across environments of that kind and keep the assignment on reset;
independent downhill routes keep their existing speed. For example:

```toml
[terrain]
ramp_crossing_speeds_m_s = [0.5, 1.5, 2.0, 2.8]
rough_crossing_speeds_m_s = [0.5, 0.8, 1.2]
rubble_crossing_speeds_m_s = [0.5, 0.8, 1.2]
```

The checkpoint's forward command limit must include every configured speed.
`training.jsonl` records actual straight-command step counts by terrain and
speed under `terrain.crossing_speed`; stop and turning frames are excluded.
These counts establish command exposure, not successful traversal.

`training.jsonl` separates one-way stairs under `terrain.stair_direction.uphill` and `terrain.stair_direction.downhill`. Each has an `environments` count and cumulative `crossings` and `failures` arrays in order of increasing difficulty. Outcomes use the level before promotion or demotion. Subtract `uphill.crossings[-1]` at update 2800 from the value at 3200 in the same run to count top-level climbs over those 400 updates. Fixed maximum climbs count as uphill. The overall stair totals include both directions and round trips. Platform starts have their own counters in `terrain.stair_platform`.

To train the stair subcase of a straight-through route, set
`terrain.stair_round_trip_fraction` to the share of eligible ascending stair
environments that should climb, cross the top platform, then descend the
same steps in one episode. The default `0.0` keeps the old uphill-only
courses; round-trip and downhill selections do not overlap. If
`stair_exit_clearance_m` is also set, the finish moves past the descent.
`training.jsonl` records `terrain.stair_round_trip` crossings, failures and
route exits. This is a training setting; fixed MuJoCo scenes are unchanged.

To learn deep postures one step at a time, add a height command curriculum.
Off by default: the height command is sampled uniformly over `base_height_range_m`
from the first update, as before. When on, it starts in a narrow band around the
standing target, and each side moves one step towards the control range once the
mean settled height error of the last `window_updates` updates stays below
`promotion_error_m`. Steps within `settle_s` of a command change are not counted.
The current band, window error and promotions are logged in `training.jsonl`
under `height_command_curriculum`.

```toml
[environment.height_command_curriculum]
initial_half_width_m = 0.02
step_m = 0.02
promotion_error_m = 0.03
window_updates = 10
settle_s = 0.3
```

With `standing_height_target_m = 0.315` and `base_height_range_m = [0.16, 0.32]`
the band starts at 0.295–0.32 m and widens only downwards. The published stage A, B
and C candidates all track the top of that band to within 25 mm, so they pass it and
the band deepens until the error reaches `promotion_error_m`. To continue from a
checkpoint that already crouches part way, set `initial_low_m` and `initial_high_m`
instead of the half width.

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

- [GOAL.md](GOAL.md) — deliverables and acceptance criteria
- [docs/experiments](docs/experiments/) — configuration, measurements, and results for every run
- [docs/research](docs/research/README.md) — source-paper notes by research question
- [tools/README.md](tools/README.md) — acceptance suite, paired pre-contact comparison, push-recovery scoring, and other analysis tools
- [Releases](https://github.com/Mtrya/go2-stride/releases) — published weights (with SHA-256), configs, logs, and videos for every experiment
