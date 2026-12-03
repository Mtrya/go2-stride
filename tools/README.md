# Go2 Stride tools

This directory is for standalone scripts that support training and validation, such as Colab launchers, trajectory plots, video comparisons, and release packaging. Run them from a checkout with the project environment installed. Scripts can import the shared `go2_stride` interfaces and use the documented console commands.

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

## Diagnose single-axis tracking on flat ground

```bash
uv run --locked python tools/probe_flat_axes.py policy.pt /tmp/go2-flat-axis-probe
```

The tool runs forward, backward, left, right, left turn, and right turn independently from the same standing pose. Each run uses 1 s of settle, 3 s at half the corresponding command bound, and 1 s of zero command. The durations are rounded to whole control steps of the checkpoint. The output directory contains a velocity CSV per run and a summary with falls, sample counts, and measured three-axis medians from the latter halves of the motion and stop intervals. If a run stops early, use its sample counts to interpret the medians.
