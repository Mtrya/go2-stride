"""Reproduce Issue #182: the formal from-scratch three-axis GPU budget.

Train the scaled flat three-axis PPO recipe from random initialization at the
budget declared in its own config (1,024 envs x 24 rollout steps x 300
iterations = 7,372,800 transitions), then score every checkpoint with the
ten-route ``score(..., "all")`` gate from tools/run_scaled_flat_ppo.py.

The #152 four-direction reference (policy-0030.pt) is replayed first, so the
scoring entry point is verified in the very same environment before training.

Prerequisites are documented in docs/experiments/scaled-flat-three-axis-gpu.md:
  * a clean worktree of the pinned source commit (``--repo``);
  * a CUDA-enabled torch first on PYTHONPATH (an overlay installed with
    ``uv pip install --target <dir> --no-deps --index-url
    https://download.pytorch.org/whl/cu132 torch==2.15.0+cu132``);
  * ffmpeg on PATH when ``--video`` is used.

Usage from the repository root::

  PYTHONPATH="<cuda-overlay>;<repo>/src" .venv/Scripts/python.exe \
      docs/experiments/assets/scaled-flat-three-axis-gpu/run.py OUT \
      --repo <clean-worktree> \
      --recipe <this-dir>/flat-ground-scaled-three-axis-pilot.toml \
      --reference /path/to/policy-0030.pt --device cuda --video
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

ISSUE = 182
SOURCE = "b7762a4d51c31b832c28253afe6ffd120eab1112"
RECIPE_SHA256 = "fa135392189484a839b25d6bdede87af4f35af448ccd7c48df688f31d97b17cb"
REFERENCE_SHA256 = "4e2a4a97db9749599bbdabdbf032ad31b4b99a8f7323c69b969759a31b5c1e41"
EXPECTED_TRAINING = {
    "num_envs": 1024,
    "iterations": 300,
    "rollout_steps": 24,
    "checkpoint_every": 100,
    "seed": 1,
}


def sha256(path: Path, *, text: bool = False) -> str:
    """Hash bytes, optionally normalising CRLF line endings first.

    Windows checkouts with core.autocrlf may turn the published LF recipe into
    CRLF; the recipe hash must still match the #159 published file. Binary
    checkpoints must never be normalised.
    """
    data = path.read_bytes()
    if text:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={repo.as_posix()}", *args],
        cwd=repo,
        text=True,
    ).strip()


def load_launcher(repo: Path):
    path = repo / "tools/run_scaled_flat_ppo.py"
    spec = importlib.util.spec_from_file_location("scaled_flat_launcher", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()

    repo, recipe, reference, output = (
        args.repo.resolve(),
        args.recipe.resolve(),
        args.reference.resolve(),
        args.output.resolve(),
    )
    if output.exists():
        raise FileExistsError(output)

    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA torch is not active; put the CUDA overlay first on PYTHONPATH")
    commit = git(repo, "rev-parse", "HEAD")
    status = git(repo, "status", "--porcelain")
    if commit != SOURCE or status:
        raise RuntimeError(f"Unexpected training source {commit}, status={status!r}")
    if sha256(recipe, text=True) != RECIPE_SHA256:
        raise RuntimeError("Recipe differs from the #159 published config")
    if sha256(reference) != REFERENCE_SHA256:
        raise RuntimeError("Reference checkpoint differs from #152 policy-0030.pt")
    settings = tomllib.loads(recipe.read_text())
    actual = {key: settings["training"][key] for key in EXPECTED_TRAINING}
    if actual != EXPECTED_TRAINING:
        raise RuntimeError(f"Unexpected training budget: {actual}")

    launcher, launcher_path = load_launcher(repo)
    torch.set_num_threads(4)
    provenance = {
        "issue": ISSUE,
        "source_commit": commit,
        "source_status": status,
        "recipe": str(recipe),
        "recipe_sha256_lf_normalised": sha256(recipe, text=True),
        "recipe_bytes_sha256": sha256(recipe),
        "reference": str(reference),
        "reference_sha256": sha256(reference),
        "launcher_sha256": sha256(launcher_path, text=True),
        "run_py_sha256": sha256(Path(__file__), text=True),
        "expected_training": EXPECTED_TRAINING,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_file": torch.__file__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device": args.device,
        "argv": sys.argv,
        "env": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONUTF8", "MUJOCO_GL")
        },
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    output.mkdir(parents=True)
    print(json.dumps({"provenance": provenance}, ensure_ascii=False), flush=True)

    four_ok = launcher.score(reference, output / "four-reference", "four", video=False)
    print(f"GO2_THREE_AXIS_GPU four_reference_6of6={four_ok}", flush=True)

    training = output / "training"
    print("GO2_THREE_AXIS_GPU training started (random initialization)", flush=True)
    launcher.train(args.device, recipe, training)
    checkpoints = sorted(training.glob("policy-*.pt"))
    if not checkpoints:
        raise RuntimeError("No checkpoints written")

    replay = output / "replay"
    replay.mkdir()
    results = {}
    for index, checkpoint in enumerate(checkpoints):
        last = index == len(checkpoints) - 1
        passed = launcher.score(
            checkpoint,
            replay / checkpoint.stem,
            "all",
            video=args.video and last,
        )
        results[checkpoint.stem] = passed
        print(f"GO2_THREE_AXIS_GPU {checkpoint.stem} all_routes_pass={passed}", flush=True)

    summary = {
        "four_reference_pass": four_ok,
        "checkpoints": [checkpoint.name for checkpoint in checkpoints],
        "all_routes_pass": results,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    provenance.update(summary)
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print("GO2_THREE_AXIS_GPU " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
