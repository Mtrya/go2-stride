"""Save a verified #409 checkpoint and its log prefix while training continues."""

import argparse
import json
import shutil
import tarfile
from hashlib import file_digest
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from inspect_perceptive_run import ABLATIONS, RECIPE, inspect_run

from go2_stride.genesis.continuation import read_settings


def log_prefix(run: Path, update: int) -> bytes:
    with (run / "training.jsonl").open("rb") as source:
        rows = list(islice(source, update))
    if len(rows) != update or not rows[-1].endswith(b"\n"):
        raise ValueError(f"Training log does not have {update} complete rows yet")
    return b"".join(rows)


def milestone_interval(update: int, verification: dict) -> int:
    training = read_settings(RECIPE)["training"]
    end = training["iterations"]
    if verification.get("ablation") is not None:
        end = 800
    elif verification.get("batch_minibatch_size") is not None:
        end = 300
    interval = training["checkpoint_every"]
    if not 0 < update <= end or update % interval:
        raise ValueError("Choose a saved update from the selected training recipe")
    return interval


def archive_checkpoint(run: Path, update: int, output: Path, *, verification=None) -> dict:
    verification = {} if verification is None else verification
    milestone_interval(update, verification)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch)
        checkpoint = f"policy-{update:04d}.pt"
        shutil.copyfile(run / checkpoint, stage / checkpoint)
        shutil.copyfile(run / "config.json", stage / "config.json")
        (stage / "training.jsonl").write_bytes(log_prefix(run, update))
        result = inspect_run(stage, update, **verification)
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


def check_existing_archive(run: Path, update: int, output: Path) -> str:
    """Confirm that a previous watcher archived this run's exact inputs."""
    checkpoint = f"policy-{update:04d}.pt"
    with (run / checkpoint).open("rb") as policy:
        digest = file_digest(policy, "sha256").hexdigest()
    with tarfile.open(output, "r:gz") as bundle:
        files = (checkpoint, "config.json", "training.jsonl", "verification.json")
        members = bundle.getmembers()
        if sorted(member.name for member in members) != sorted(files) or not all(
            member.isfile() for member in members
        ):
            raise ValueError(f"{output}: unexpected archive contents")
        with bundle.extractfile(checkpoint) as weights:
            archived_digest = file_digest(weights, "sha256").hexdigest()
        with bundle.extractfile("config.json") as config:
            archived_config = config.read()
        with bundle.extractfile("training.jsonl") as log:
            archived_log = log.read()
        with bundle.extractfile("verification.json") as verification:
            report = json.load(verification)
    if (
        archived_digest != digest
        or archived_config != (run / "config.json").read_bytes()
        or archived_log != log_prefix(run, update)
        or report["verified_updates"] != update
        or report["checkpoint_sha256"] != digest
    ):
        raise ValueError(f"{output}: archive does not match this run at update {update}")
    return digest


def watch_checkpoints(
    run: Path,
    directory: Path,
    until: int,
    timeout_s: int,
    *,
    resume: bool = False,
    verification=None,
) -> None:
    """Archive each saved milestone as it becomes available."""
    verification = {} if verification is None else verification
    every = milestone_interval(until, verification)
    if timeout_s < 1:
        raise ValueError("The timeout must be positive")
    directory.mkdir(parents=True, exist_ok=resume)
    for update in range(every, until + 1, every):
        checkpoint = run / f"policy-{update:04d}.pt"
        output = directory / f"409-update-{update:04d}.tar.gz"
        if resume and output.exists():
            digest = check_existing_archive(run, update, output)
            if verification.get("baseline_config") is not None:
                inspect_run(run, update, digest, **verification)
            print(f"Already archived {output}  policy SHA-256 {digest}", flush=True)
            continue
        deadline = monotonic() + timeout_s
        last_error = None
        print(f"Waiting for {checkpoint.name}", flush=True)
        while True:
            try:
                result = archive_checkpoint(run, update, output, verification=verification)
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
        "--resume", action="store_true", help="Verify and reuse existing archives in watch mode"
    )
    parser.add_argument(
        "--timeout-s", type=int, default=1800, help="Seconds allowed per milestone in watch mode"
    )
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--ablation", choices=ABLATIONS)
    comparison.add_argument("--batch-minibatch-size", type=int)
    parser.add_argument("--baseline-config", type=Path)
    parser.add_argument("--seed", type=int, help="Expected seed for the selected comparison")
    args = parser.parse_args()
    if args.resume and not args.watch:
        parser.error("--resume requires --watch")
    comparison_selected = args.ablation is not None or args.batch_minibatch_size is not None
    if comparison_selected != (args.baseline_config is not None):
        parser.error("Specify a comparison and the original run's config.json together")
    if args.batch_minibatch_size is not None and args.batch_minibatch_size <= 0:
        parser.error("A batch comparison requires a positive minibatch size")
    if args.seed is not None and (args.seed < 0 or not comparison_selected):
        parser.error("A comparison must specify a nonnegative seed")
    verification = {
        "ablation": args.ablation,
        "batch_minibatch_size": args.batch_minibatch_size,
        "baseline_config": args.baseline_config,
        "seed": args.seed,
    }
    try:
        if args.watch:
            watch_checkpoints(
                args.run,
                args.output,
                args.update,
                args.timeout_s,
                resume=args.resume,
                verification=verification,
            )
            return
        result = archive_checkpoint(args.run, args.update, args.output, verification=verification)
    except (OSError, ValueError, KeyError, RuntimeError, EOFError, tarfile.TarError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
