"""Preflight a Genesis ``--init-policy`` continuation before starting a run.

Run from the repository root:

    uv run --locked python tools/check_init_policy.py \
        configs/perceptive-v2-stage-b.toml /path/to/policy.pt

The command prints a JSON report of every control/policy field that differs
from the checkpoint and exits with status 1 when the trainer would reject the
checkpoint. It needs neither Genesis nor a GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from go2_stride.genesis.continuation import continuation_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Training TOML config")
    parser.add_argument("checkpoint", type=Path, help="Policy checkpoint for --init-policy")
    parser.add_argument(
        "--init-forward-grid",
        action="store_true",
        help="Check the checkpoint against a re-gridded probe set, as --init-forward-grid",
    )
    parser.add_argument(
        "--init-actor-only",
        action="store_true",
        help="Allow a different critic input width, as --init-actor-only",
    )
    parser.add_argument(
        "--allow-action-scale-change",
        action="store_true",
        help="Allow a different action scale (deliberate warm-start experiment)",
    )
    args = parser.parse_args(argv)
    report = continuation_report(
        args.config,
        args.checkpoint,
        forward_grid=args.init_forward_grid,
        actor_only=args.init_actor_only,
        allow_action_scale=args.allow_action_scale_change,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["compatible"]:
        print(
            f"INCOMPATIBLE: {len(report['mismatches'])} field(s) differ; "
            "go2-genesis-train would reject --init-policy.",
            file=sys.stderr,
        )
    return 0 if report["compatible"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
