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
