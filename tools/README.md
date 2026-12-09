# Go2 Stride tools

This directory is for standalone scripts that support training and validation, such as Colab launchers, trajectory plots, video comparisons, and release packaging. Run them from a checkout with the project environment installed. Scripts can import the shared `go2_stride` interfaces and use the documented console commands.


## Run the MuJoCo acceptance suite

```bash
uv run --locked python tools/eval_acceptance.py policy.pt go2-acceptance-dev --split dev
```

Use `--case` to select individual scenarios, `--no-video` for trace-only runs, and `--split held-out` for final validation. Repeat a forward-height checkpoint with `--flat-forward-height` to remove the geometry ahead of the base from its input while keeping the same collision scene. The [original 17-case criteria and frozen-policy example](../docs/experiments/acceptance-baseline.md) describe the tracking and gait gates.

Both splits count the following four stress cases in the 21-case total. They record velocity errors and require a complete, finite rollout without a fall.

- `high-speed-whip` and `high-speed-slalom` exercise abrupt high-speed direction changes and use the standard standing gates at the final stop.
- `ramp-sprint-through` commands 2.8 m/s for 3 s after a 0.6 s stand, then stops for 2 s. The finish is 0.35 m beyond the far edge of the ramp platform.
- `terrain-straight-through` commands 0.9 m/s for 8 s after a 0.6 s stand. All four subcases in `results.terrain-straight-through.subcases` must reach the finish within their lanes. The stair course has a stepped descent after the top platform.

The supplementary `ramp-platform` case repeats the ramp tracking course with an extended platform to separate the ramp from its abrupt drop ([#401](https://github.com/Mtrya/go2-stride/issues/401)).

Use `--split dev --case stairs-down` to evaluate a descent from the top platform
of the development stairs. This opt-in case is reported in the supplementary
group.

Use `--split dev --case sprint-stop` to add a 2.8 m/s straight run before
the final stop in the standard running sequence. The report scores the
running phase and the final standing window and writes the motion traces.
This supplementary case requires a checkpoint supporting 2.8 m/s.

## Compare foot motion before obstacle contact

Use a matched pair of MuJoCo rollouts. Generate stairs and flat scenes from the same pinned model. Evaluate them with the same checkpoint, starting pose, and command schedule. The following uses the stair scene's regular schedule for both runs.

```bash
run_dir=$(mktemp -d)
uv run --locked go2-mujoco-terrain stairs "$run_dir/stairs"
uv run --locked go2-mujoco-terrain flat "$run_dir/flat"
schedule="$run_dir/stairs/regular.json"

uv run --locked go2-mujoco-eval policy.pt --terrain-dir "$run_dir/stairs" \
  --schedule "$schedule" --track-obstacle-contact \
  --metrics-out "$run_dir/stairs.json" --trajectory-out "$run_dir/stairs-speed.csv" \
  --foot-trajectory-out "$run_dir/stairs-feet.csv"
uv run --locked go2-mujoco-eval policy.pt --terrain-dir "$run_dir/flat" \
  --schedule "$schedule" --trajectory-out "$run_dir/flat-speed.csv" \
  --foot-trajectory-out "$run_dir/flat-feet.csv"
uv run --locked python tools/compare_pre_contact.py \
  --obstacle-metrics "$run_dir/stairs.json" --obstacle-trajectory "$run_dir/stairs-speed.csv" \
  --obstacle-feet "$run_dir/stairs-feet.csv" --control-trajectory "$run_dir/flat-speed.csv" \
  --control-feet "$run_dir/flat-feet.csv" --output "$run_dir/pre-contact.csv"
```

The tool checks that times and commands agree through the control interval containing the first obstacle contact. The output gives each foot's world coordinates in both runs and the obstacle-minus-control difference at samples strictly before contact. If contact happened before the first foot sample, the CSV contains only its header. A run with no recorded obstacle contact reports a diagnostic. Matched initial states and evaluation settings are part of the experiment setup.

## Replay the six flat routes with a video for each

`tools/review_flat_gait.py` re-runs the gated flat-PPO six-route replay from a
checkpoint and exports one side-view MP4 per route (the training launcher only
exports `restart`). It uses the same schedules and segment scorer as
`run_scaled_flat_ppo.py`, so its `summary.json` is directly comparable with a
published experiment. Pass `--published-summary` to write `comparison.json`
with per-route verdicts and the largest numeric deviations.

```bash
uv run --locked python tools/review_flat_gait.py \
    --checkpoint /path/policy-0030.pt --output /tmp/go2-gait-review \
    --published-summary /path/replay/slip-05-policy-0030/summary.json
```

The script needs FFmpeg for video encoding (and an OpenGL context). See
[the independent gait review](../docs/experiments/scaled-flat-gait-review.md)
for the frame-by-frame judgement and the accompanying foot-contact analysis.

## Price a policy's tracking errors in training reward

`tools/probe_tracking_sweep.py` replays a checkpoint on the default flat scene over a list of forward commands, each from the same standing start (2 s at rest, 4 s commanded, 1 s at rest again). For every command and each 1 s window of the commanded phase it writes measured forward speed, standing height, contact timing ( touchdowns per foot, duty, swing time and clearance) and the terms of a training reward recomputed from the MuJoCo trajectory. Use it to see what a policy gives up when it ignores a command axis, before spending GPU time on a reward change.

```bash
uv run --locked python tools/probe_tracking_sweep.py policy.pt configs/stage-a-minimal-clean.toml sweep
uv run --locked python tools/probe_tracking_sweep.py policy.pt runs/stage-a/config.json crouch-0.17 \
  --vx 0.0,0.4,0.9 --height 0.17
```

The config argument is a training TOML or a run's `config.json`; only its reward weights are read. `sweep.csv` holds one row per command and window, with one `term_<name>` column per reward term; the per-run speed, foot and motion CSVs sit beside it. `action_rate`, `feet_stumble` and `fall` need simulator signals the trajectory lacks and are not included, and `vertical_velocity` uses the height difference between steps. The result directory must not exist.

## Preflight an `--init-policy` continuation

`go2-genesis-train` rejects `--init-policy` unless the checkpoint's control and
actor settings match the training config. Check before starting a GPU run; the
tool needs neither Genesis nor a GPU and prints every differing field.

```bash
uv run --locked python tools/check_init_policy.py \
    configs/rough-terrain-scaled-curriculum.toml /path/to/policy.pt
```

Exit status 0 means compatible, 1 means the trainer would reject the
checkpoint. `configs/rough-terrain-scaled-curriculum.toml` carries the scaled
flat-ground observations and network settings, so a #126-series checkpoint can
be continued into the 9-level terrain curriculum. The instrumented regression is
in `tests/test_scaled_terrain_continuation.py`.

## Configure a dense terrain-height encoder

Use these settings in the `[policy]` section of a Genesis training
configuration. Remove any existing `forward_height_probes_m` setting.

```toml
[policy]
forward_height_grid_m = { x = [-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1], y = [-0.45, -0.35, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25, 0.35, 0.45] }
forward_height_encoder = "cnn"
forward_height_encoder_sizes = [8, 16, 24]
```

The axes are in meters relative to the Go2 base. Each row has one forward
offset, with its lateral offsets ordered from right to left. The first two
encoder sizes are convolution channels. The last is the number of height
features fused with proprioception. Start the CNN from fresh weights.

`go2-mujoco-eval`, `go2-mujoco-teleop` and `go2-demo --checkpoint` read the
height grid and encoder settings from the resulting checkpoint.

## Diagnose single-axis tracking on flat ground

```bash
uv run --locked python tools/probe_flat_axes.py policy.pt /tmp/go2-flat-axis-probe
```

The tool runs forward, backward, left, right, left turn, and right turn independently from the same standing pose. Each run uses 1 s of settle, 3 s at half the corresponding command bound, and 1 s of zero command. The durations are rounded to whole control steps of the checkpoint. The output directory contains a velocity CSV per run and a summary with falls, sample counts, and measured three-axis medians from the latter halves of the motion and stop intervals. If a run stops early, use its sample counts to interpret the medians.

## Score lateral push recovery

Run the same checkpoint, scene, initial pose and schedule twice. Apply a fixed world +Y force in the disturbed run.

```bash
weight=/path/to/retain-forward/policy-0200.pt
run=$(mktemp -d)
cat > "$run/commands.json" <<'EOF'
[
  {"duration_s": 1.0, "vx_m_s": 0,   "vy_m_s": 0, "wz_rad_s": 0},
  {"duration_s": 6.0, "vx_m_s": 0.5, "vy_m_s": 0, "wz_rad_s": 0},
  {"duration_s": 1.0, "vx_m_s": 0,   "vy_m_s": 0, "wz_rad_s": 0}
]
EOF
uv run --locked go2-mujoco-eval "$weight" --schedule "$run/commands.json" \
  --metrics-out "$run/control.json" --trajectory-out "$run/control.csv"
uv run --locked go2-mujoco-eval "$weight" --schedule "$run/commands.json" \
  --lateral-push 3.0 0.2 25 --metrics-out "$run/push.json" --trajectory-out "$run/push.csv"
uv run --locked python tools/score_lateral_push.py \
  --control-metrics "$run/control.json" --control-trajectory "$run/control.csv" \
  --disturbed-metrics "$run/push.json" --disturbed-trajectory "$run/push.csv" \
  --output "$run/score.json"
```

The scorer compares aligned samples through the shorter run, verifies common commands, and reports any pre-push mismatch. The push window includes control samples whose preceding intervals contained the force. It measures the difference in measured body-frame `vy` and separately reports the peak difference in world-frame base Y position. Recovery starts at the first post-release sample where the absolute paired `vy` error is at most 0.10 m/s for 0.50 s of consecutive control intervals. Use `--speed-tolerance-m-s` and `--hold-s` to set these thresholds consistently across arms. Recovery time is measured from force release. It is `null` if the runs end or a fall interrupts the hold interval.

## Evaluate a terrain-curriculum candidate on development scenes

`tools/eval_terrain_candidate.py` generates the ten development scenes from the pinned model with the `development` split (seed 103) and replays one checkpoint on each. It writes metrics JSON, velocity and foot CSVs, a `summary.json` with route completion, falls, clearance time and three-axis RMSE, plus optional MP4 follow views. Scene dimensions match the nine-level Genesis curriculum; held-out dimensions and seed are deliberately excluded.

```bash
uv run --locked python tools/eval_terrain_candidate.py \
    /path/policy-0200.pt /tmp/terrain-eval \
    --videos flat ramp-8deg stairs-25mm obstacles-30mm
```

Use a fresh output directory for each run; the tool refuses to overwrite an existing one.

## Train turns and stops on rough terrain

In a Genesis training config, set `maneuver_fraction = 0.15` in the existing
`[terrain]` section to select 15% of ramp, rough and rubble episodes for a
maneuver. The default is zero. Selected robots follow the normal crossing
command until their bases reach 0.15 m past the terrain entrance. They stop
for 1.2 s, then take two 0.8 s oblique sections with opposite yaw and lateral
commands. The sections use 80% and 120% of the nominal crossing speed,
capped at 1.0 m/s, before resuming the nominal crossing. The first turn
direction is sampled at each reset. Start with these commands on
`rough-development` to include rough and rubble.

With the option enabled, each rollout records
`terrain.maneuver_command_steps` in `training.jsonl`. The counts are split
by terrain and show how many robot control steps sampled each part of the
maneuver. Check these before interpreting policy performance.

For the development comparison, use the two files from the
[published comparison archive](https://github.com/Mtrya/go2-stride/releases/download/go2-perceptive-terrain-commands/perception-terrain-command-results.tar.gz).
Start from `full-speed-perceptive-terrain-command-control.toml` and remove
`obstacle_start_hold_s`, `terrain_command_mix` and `posture_command_sampling`
from its `[environment]` section. Save two copies as `control.toml` and
`maneuver.toml`. The only difference is `maneuver_fraction = 0.15` under
`[terrain]` in the second file. The initial weight is
`perception-terrain-command-control/policy-0100.pt` from the same archive.
Its SHA-256 is `852a387c94ce5d8094fe238e6a59f0a5874caebc894269b337437d8163987e94`.

```sh
weight=perception-terrain-command-control/policy-0100.pt
for arm in control maneuver; do
    uv run --locked python tools/check_init_policy.py "$arm.toml" "$weight" || exit
done
```

After both compatibility checks pass, run both arms with the same two seeds,
128 environments, 24 steps per rollout and 150 updates. These commands use
fresh output directories and require the installed Genesis extra.

```sh
for seed in 1 2; do
    for arm in control maneuver; do
        run="runs/terrain-maneuver/$arm-$seed"
        uv run --locked --extra genesis go2-genesis-train --device cuda \
            --config "$arm.toml" --init-policy "$weight" --seed "$seed" \
            --num-envs 128 --rollout-steps 24 --iterations 150 --output "$run" || exit
        uv run --locked python tools/eval_acceptance.py "$run/policy-0150.pt" "$run/dev" \
            --split dev --case ramp --case rough --case rubble --case stairs \
            --case obstacles --case stand --case running-stop || exit
    done
done
```

Compare on-terrain stops, oblique tracking, route completion and falls for
`ramp`, `rough` and `rubble`. Use `stairs`, `obstacles`, `stand` and
`running-stop` to check for regressions in other capabilities. Retain the
training logs, trajectory CSVs and follow-view videos for each seed.
