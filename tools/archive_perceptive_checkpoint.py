"""Save a verified #409 checkpoint and its log prefix while training continues."""

import argparse
import json
import shutil
import tarfile
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from inspect_perceptive_run import RECIPE, inspect_run

from go2_stride.genesis.continuation import read_settings


def archive_checkpoint(run: Path, update: int, output: Path) -> dict:
    training = read_settings(RECIPE)["training"]
    if not 0 < update <= training["iterations"] or update % training["checkpoint_every"]:
        raise ValueError("Choose a saved update from the frozen #409 recipe")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch)
        checkpoint = f"policy-{update:04d}.pt"
        shutil.copyfile(run / checkpoint, stage / checkpoint)
        shutil.copyfile(run / "config.json", stage / "config.json")
        with (run / "training.jsonl").open("rb") as source:
            rows = list(islice(source, update))
        if len(rows) != update or not rows[-1].endswith(b"\n"):
            raise ValueError(f"Training log does not have {update} complete rows yet")
        (stage / "training.jsonl").write_bytes(b"".join(rows))
        result = inspect_run(stage, update)
        (stage / "verification.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        archive = stage / "checkpoint.tar.gz"
        with tarfile.open(archive, "w:gz") as bundle:
            for name in (checkpoint, "config.json", "training.jsonl", "verification.json"):
                bundle.add(stage / name, arcname=name)
        if output.exists():
            raise FileExistsError(output)
        archive.replace(output)
    return result


def watch_checkpoints(run: Path, directory: Path, until: int, timeout_s: int) -> None:
    """Archive each saved milestone as it becomes available."""
    training = read_settings(RECIPE)["training"]
    every = training["checkpoint_every"]
    if not 0 < until <= training["iterations"] or until % every:
        raise ValueError("Choose a saved update from the frozen #409 recipe")
    if timeout_s < 1:
        raise ValueError("The timeout must be positive")
    directory.mkdir(parents=True, exist_ok=False)
    for update in range(every, until + 1, every):
        checkpoint = run / f"policy-{update:04d}.pt"
        output = directory / f"409-update-{update:04d}.tar.gz"
        deadline = monotonic() + timeout_s
        last_error = None
        print(f"Waiting for {checkpoint.name}", flush=True)
        while True:
            try:
                result = archive_checkpoint(run, update, output)
            except (FileNotFoundError, ValueError, RuntimeError, EOFError) as error:
                if monotonic() >= deadline:
                    raise TimeoutError(f"Could not archive update {update}: {error}") from error
                message = str(error)
                if not isinstance(error, FileNotFoundError) and message != last_error:
                    print(f"Update {update} is not ready: {message}", flush=True)
                    last_error = message
                sleep(min(5, max(0, deadline - monotonic())))
            else:
                print(f"{output}  policy SHA-256 {result['checkpoint_sha256']}", flush=True)
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("update", type=int)
    parser.add_argument("output", type=Path, help="New .tar.gz file or new --watch directory")
    parser.add_argument("--watch", action="store_true", help="Watch all milestones through update")
    parser.add_argument(
        "--timeout-s", type=int, default=1800, help="Seconds allowed per milestone in watch mode"
    )
    args = parser.parse_args()
    try:
        if args.watch:
            watch_checkpoints(args.run, args.output, args.update, args.timeout_s)
            return
        result = archive_checkpoint(args.run, args.update, args.output)
    except (OSError, ValueError, KeyError, RuntimeError, EOFError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
