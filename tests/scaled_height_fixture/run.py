"""Repeat the four-direction CPU pilot with one higher posture reward."""

import argparse
import json
import sys
import tomllib
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
from run_scaled_flat_ppo import score, train  # noqa: E402


def main(output):
    torch.set_num_threads(4)
    output.mkdir()
    baseline = (REPO / "configs/flat-ground-scaled-four-axis.toml").read_text()
    new = baseline.replace("[environment]\n", "[environment]\nbase_height = 30.0\n")
    assert tomllib.loads(new)["environment"]["base_height"] == 30.0
    config = output / "height-30.toml"
    config.write_text(new)
    training = output / "four-training"
    train("cpu", config, training, num_envs=128, iterations=200)
    results = {}
    evaluation = output / "four-replay"
    evaluation.mkdir()
    for checkpoint in sorted(training.glob("policy-*.pt")):
        results[checkpoint.name] = score(
            checkpoint, evaluation / checkpoint.stem, "four", video=checkpoint.stem == "policy-0200"
        )
    (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
