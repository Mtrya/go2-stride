"""Use the original gated launcher, replacing only its four-direction recipe path."""

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import tomllib
from pathlib import Path

SOURCE = "3be566998938fff09a2e5f9070292da09cf62b92"


def recursive_diff(a, b, prefix=""):
    if isinstance(a, dict) and isinstance(b, dict):
        result = []
        for key in sorted(a.keys() | b.keys()):
            result.extend(
                recursive_diff(a.get(key), b.get(key), f"{prefix}.{key}" if prefix else key)
            )
        return result
    return [] if a == b else [{"field": prefix, "baseline": a, "candidate": b}]


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={repo.as_posix()}", *args], cwd=repo, text=True
    ).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument(
        "--recipe",
        type=Path,
        default=Path(__file__).with_name("flat-ground-scaled-four-axis-switching.toml"),
    )
    args = parser.parse_args()
    args.repo, args.recipe, args.output = (
        args.repo.resolve(),
        args.recipe.resolve(),
        args.output.resolve(),
    )
    if args.output.exists():
        raise FileExistsError(args.output)
    commit, status = git(args.repo, "rev-parse", "HEAD"), git(args.repo, "status", "--porcelain")
    if commit != SOURCE or status:
        raise RuntimeError(f"Unexpected source {commit}, status={status!r}")
    baseline = args.repo / "configs/flat-ground-scaled-four-axis.toml"
    difference = recursive_diff(
        tomllib.loads(baseline.read_text()), tomllib.loads(args.recipe.read_text())
    )
    assert difference == [
        {"field": "environment.command_hold_s", "baseline": 12.0, "candidate": 2.0}
    ]
    spec = importlib.util.spec_from_file_location(
        "scaled_flat_original", args.repo / "tools/run_scaled_flat_ppo.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.RECIPES["four"] = args.recipe
    assert module.run_stage.__globals__["RECIPES"] is module.RECIPES
    assert module.run_stage.__globals__["RECIPES"]["four"] == args.recipe
    assert module.RECIPES["all"] == args.repo / "configs/flat-ground-scaled-all-axes.toml"
    provenance = {
        "issue": 146,
        "source_commit": commit,
        "source_status": status,
        "wrapper_argv": sys.argv,
        "recursive_recipe_diff": difference,
        "run_stage_globals_use_candidate": True,
        "sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                baseline,
                args.recipe,
                module.RECIPES["all"],
                args.repo / "tools/run_scaled_flat_ppo.py",
                args.repo / "uv.lock",
            ]
        },
    }
    print(json.dumps({"configuration_verified": provenance}), flush=True)
    result = module.main([str(args.output)])
    (args.output / "configuration-verification.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    raise SystemExit(main())
