# Go2 Stride tools

This directory is for standalone scripts that support training and validation, such as Colab launchers, trajectory plots, video comparisons, and release packaging. Run them from a checkout with the project environment installed. Scripts can import the shared `go2_stride` interfaces and use the documented console commands.


## Run the MuJoCo acceptance suite

```bash
uv run --locked python tools/eval_acceptance.py policy.pt go2-acceptance-dev --split dev
```

Use `--case` to select individual scenarios, `--no-video` for trace-only runs, and `--split held-out` for final validation. The supplementary `ramp-platform` case repeats the ramp course with the landing platform extended, separating ramp tracking from the 169 mm drop at the platform edge ([#401](https://github.com/Mtrya/go2-stride/issues/401)); it is reported in its own group and stays outside the 17-case acceptance total. Repeat a forward-height checkpoint with `--flat-forward-height` to remove the geometry ahead of the base from its input while keeping the same collision scene. Read the [acceptance criteria and frozen-policy example](../docs/experiments/acceptance-baseline.md) before comparing checkpoints.

Use `--split dev --case stairs-down` to evaluate a descent from the top platform
of the development stairs. This opt-in case is reported in the supplementary
group and stays outside the 17-case acceptance total.

To record representative successful motions, use `--video-all` with repeated
`--case` arguments. Each executed case writes `rollout.mp4` alongside the same
acceptance report.

Each rollout's `first_fall` records the first sample that triggered the existing
fall criterion. It reports the tilt check and, when applicable, the torso and
external geometry IDs, named external geometry, and signed contact distance.

For the [#409 forward-height comparison](https://github.com/Mtrya/go2-stride/issues/409), run the same acceptance cases and split with the candidate, the candidate with masked height, and the proprioceptive reference. Pass the three output directories to:

```sh
uv run --locked python tools/compare_perceptive_acceptance.py dev-live dev-masked dev-proprio dev-comparison --require-full-suite
```

The comparison checks checkpoint identity, input mode, and matching scene parameters and commands. It records each verdict and, for stairs, discrete obstacles, continuous rough terrain, and rubble, aligns the feet before the earlier terrain contact in each pair. The aligned CSV expresses foot positions as world-axis offsets from the base. The summary also records each front foot's peak world height and the world position and time of its first sampled landing after losing support. A landing outside the common pre-contact window or without contact telemetry is recorded as null. A missing obstacle contact or incomplete trace is recorded in the summary. Use the held-out split after freezing the final checkpoints.

For final comparisons, `--require-full-suite` also checks all 17 scored cases
and the two separate operator and supplementary cases against the fixed split
definitions. It expects every case to have a rollout, including failed cases,
and checks that the velocity, body state, and foot CSVs contain the reported
number of control samples with matching timestamps and four named feet at
every step. The velocity and explicit height commands must also match the
fixed schedule tick by tick. It recomputes the reported acceptance totals. Omit the flag
for a comparison of selected diagnostic cases.

For stairs and obstacles the comparison also reports the first lane exit and
whether the first all-foot clearance occurred earlier. The acceptance verdict
comes from the original evaluator.

Each executed case also retains its fall flag. When the original rollout
includes a first-fall record, the comparison carries it through unchanged.

## Verify a perceptive training checkpoint

For the frozen [#409 development run](https://github.com/Mtrya/go2-stride/issues/409), review
`config.json`, the log prefix through the selected update, and its saved policy together:

```sh
uv run --locked python tools/inspect_perceptive_run.py "$RUN_DIR" 100 --expected-sha256 "$HASH"
```

Set the optional hash to the producer's published SHA-256. The CPU verifier reports transition
counts, observed noise modes, maneuver command steps and the first update with each maneuver
phase. For each terrain it also reports the first crossing and first reported occupancy above the
entry level, plus the level occupancy and cumulative crossing and failure counts at the selected
update. A null means the event has no supporting log entry through that update. Maneuver steps
can begin before a crossing completes, so use the development evaluation to measure policy
behavior.

For the three 800-update [#446 ablations](https://github.com/Mtrya/go2-stride/issues/446),
pass the original published `config.json` and select `no-hip`, `no-maneuvers`, or
`no-sagittal`. The verifier checks that the resolved control, policy, environment,
terrain, and PPO settings differ only at the selected setting. It also checks
the 800-update budget and compares the baseline's recorded physics settings.
Evaluate the fixed development `stand` case with
the same checkpoint to measure stationary support.

```sh
uv run --locked python tools/inspect_perceptive_run.py "$ARM_DIR" 500 \
  --ablation no-maneuvers --baseline-config "$BASELINE_DIR/config.json" \
  --expected-sha256 "$HASH"
uv run --locked python tools/eval_acceptance.py "$ARM_DIR/policy-0500.pt" dev-stand-0500 \
  --split dev --case stand --no-video
```

For the #446 1,024-environment run, use the producer's declared PPO minibatch
size as `N`. The verifier compares the resolved settings to the original
run, allowing the new environment count, 300-update budget and stated
minibatch size. It totals the realized command counts from each rollout.
Update 100 has the same 2,457,600 transitions as the original update 800.
For a different training seed, pass `--seed N` to either verifier or archiver.
The verifier checks the seed in the resolved config and recomputes its course
manifest. Compare runs using the same seed when holding terrain geometry fixed.

```sh
uv run --locked python tools/inspect_perceptive_run.py "$BATCH_DIR" 100 \
  --batch-minibatch-size "$N" --baseline-config "$BASELINE_DIR/config.json" \
  --expected-sha256 "$HASH"
```

When the log includes the obstacle breakdown, the verifier reports first crossing updates
and cumulative results by layout and by commanded speed. It also sums sampled command steps
for each speed. These are separate breakdowns; the training log does not report results for
individual layout and speed combinations.

If `config.json` includes the generated course list, the verifier checks
its layouts, levels, seeds, parameters, and finish positions against the
frozen training recipe. The course count is null for older inputs without
that list.

While training is still running on a temporary VM, archive the first saved
checkpoint and subsequent milestones from the separate verification checkout.
Use a destination on persistent storage or transfer the new archive off the VM
before launching the slower development evaluations.

```sh
uv run --locked python tools/archive_perceptive_checkpoint.py "$RUN_DIR" 100 "$BACKUP_DIR/409-update-0100.tar.gz"
```

For unattended backups, start the watcher alongside the training job and give
it a new subdirectory on persistent storage for this run. It archives every
saved milestone through the requested update and prints each policy digest.
The per-milestone timeout defaults to 30 minutes. A timeout leaves all earlier
archives available.

```sh
uv run --locked python tools/archive_perceptive_checkpoint.py "$RUN_DIR" 1500 "$BACKUP_DIR/409-restart" --watch
```

For a #446 comparison, pass the same selector and baseline config used by
`inspect_perceptive_run.py`. Use a separate directory for each training run.

```sh
uv run --locked python tools/archive_perceptive_checkpoint.py "$BATCH_DIR" 300 "$BACKUP_DIR/446-batch" \
  --watch --batch-minibatch-size "$N" --baseline-config "$BASELINE_DIR/config.json"
```

If the watcher stops while the training files are still available, rerun the
same command with `--resume`. It checks existing archives against the
checkpoint, configuration, and log prefix of the same run before continuing
with the next milestone. Use a new backup directory when starting a separate
training run.

The archive contains the checkpoint, resolved configuration, training log
through the requested update, and the verification report with the checkpoint
digest. If the checkpoint is still being written, retry the same command after
the save finishes. To recheck a downloaded copy, extract it into an empty
directory and run `inspect_perceptive_run.py` on that directory using the
published checkpoint hash. The saved policy supports MuJoCo replay and
initializing a new training run. Resuming the same optimizer state requires
a separate PPO optimizer snapshot.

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

The tool checks that times, three velocity commands, and any recorded base height commands agree
through the control interval containing the first obstacle contact. Two traces without height
commands can still be compared. The output gives each foot's world coordinates in both runs and the obstacle-minus-control difference at samples strictly before contact. If contact happened before the first foot sample, the CSV contains only its header. A run with no recorded obstacle contact reports a diagnostic. Matched initial states and evaluation settings are part of the experiment setup.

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
