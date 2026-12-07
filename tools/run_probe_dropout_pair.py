"""Train the #368 comparison on CUDA in an existing Go2 environment."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from go2_stride.genesis.continuation import continuation_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = args.config.read_text(encoding="utf-8")
    if text.count("[environment]") != 1 or "forward_probe_dropout_probability" in text:
        parser.error("Use the published unmasked configuration")
    report = continuation_report(args.config, args.checkpoint)
    if not report["compatible"]:
        raise ValueError(json.dumps(report, ensure_ascii=False))

    args.output.mkdir()
    configs = {}
    for name, probability in (("control", 0.0), ("dropout", 0.50)):
        config = args.output / f"{name}.toml"
        config.write_text(
            text.replace(
                "[environment]", f"[environment]\nforward_probe_dropout_probability = {probability}"
            ),
            encoding="utf-8",
        )
        configs[name] = config

    runs = [("smoke", "dropout", 1, 32, 8)]
    runs.extend((f"{arm}-seed-{seed}", arm, seed, 128, 300) for seed in (1, 2) for arm in configs)
    for name, arm, seed, environments, updates in runs:
        run = args.output / name
        print(f"GO2_GPU_START {name} environments={environments} updates={updates}", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-P",
                "-B",
                "-u",
                "-m",
                "go2_stride.genesis.train",
                "--device",
                "cuda",
                "--config",
                str(configs[arm]),
                "--init-policy",
                str(args.checkpoint),
                "--output",
                str(run),
                "--seed",
                str(seed),
                "--num-envs",
                str(environments),
                "--iterations",
                str(updates),
            ],
            check=True,
        )
        if not (run / f"policy-{updates:04d}.pt").is_file():
            raise RuntimeError(f"Missing checkpoint for {name}")
        if arm == "dropout":
            with (run / "training.jsonl").open(encoding="utf-8") as rows:
                masked_frames = sum(json.loads(row)["masked_forward_probe_frames"] for row in rows)
            if not masked_frames:
                raise RuntimeError(f"No actual masked frames in {name}")
        print(f"GO2_GPU_DONE {name}", flush=True)


if __name__ == "__main__":
    main()
