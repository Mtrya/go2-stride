"""Archive a saved Genesis checkpoint and its training log through that update."""

import argparse
import json
import os
import shutil
import tarfile
from dataclasses import asdict
from hashlib import file_digest
from io import BytesIO
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from go2_stride.rl.policy import load_policy


def log_prefix(path: Path, update: int, steps_per_update: int) -> bytes:
    with path.open("rb") as stream:
        rows = list(islice(stream, update))
    if len(rows) < update or not rows[-1].endswith(b"\n"):
        raise FileNotFoundError(f"Training log does not yet contain {update} complete updates")
    for iteration, line in enumerate(rows, 1):
        row = json.loads(line)
        if row["iteration"] != iteration or row["transitions"] != iteration * steps_per_update:
            raise ValueError(f"Unexpected update or transition count at log row {iteration}")
    return b"".join(rows)


def archive_checkpoint(run: Path, update: int, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    config_bytes = (run / "config.json").read_bytes()
    config = json.loads(config_bytes)
    training = config["training"]
    iterations = training["iterations"]
    if not 0 < update <= iterations or (
        update != iterations and update % training["checkpoint_every"]
    ):
        raise ValueError("Choose a checkpoint update saved by this run")
    checkpoint = run / f"policy-{update:04d}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    steps = training["num_envs"] * training["rollout_steps"]
    logs = log_prefix(run / "training.jsonl", update, steps)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch)
        weights = Path(shutil.copyfile(checkpoint, stage / checkpoint.name))
        policy, control = load_policy(weights)
        for name, settings in (("control", control), ("policy", policy.config)):
            if json.loads(json.dumps(asdict(settings))) != config[name]:
                raise ValueError(f"Checkpoint {name} settings differ from config.json")
        with weights.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        manifest = {
            "checkpoint": checkpoint.name,
            "checkpoint_sha256": digest,
            "verified_updates": update,
            "verified_transitions": update * steps,
            "training_seed": training["seed"],
        }
        verification = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        archive = stage / "checkpoint.tar.gz"
        with tarfile.open(archive, "w:gz") as bundle:
            bundle.add(weights, arcname=weights.name)
            for name, payload in (
                ("config.json", config_bytes),
                ("training.jsonl", logs),
                ("verification.json", verification.encode("utf-8")),
            ):
                entry = tarfile.TarInfo(name)
                entry.size = len(payload)
                bundle.addfile(entry, BytesIO(payload))
        # Publish the complete archive without replacing an existing copy.
        if os.name == "nt":
            archive.rename(output)
        else:
            output.hardlink_to(archive)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("update", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args(argv)
    if args.update < 1 or args.wait_seconds < 0:
        parser.error("The update must be positive and the wait nonnegative")
    deadline = monotonic() + args.wait_seconds
    try:
        while True:
            try:
                result = archive_checkpoint(args.run, args.update, args.output)
            except FileNotFoundError:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise
                sleep(min(2, remaining))
            else:
                print(json.dumps(result, indent=2, allow_nan=False))
                return 0
    except (OSError, ValueError, KeyError, RuntimeError, EOFError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
