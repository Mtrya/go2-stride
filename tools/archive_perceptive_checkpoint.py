"""Save a verified #409 checkpoint and its log prefix while training continues."""

import argparse
import json
import shutil
import tarfile
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("update", type=int)
    parser.add_argument("output", type=Path, help="New .tar.gz file")
    args = parser.parse_args()
    try:
        result = archive_checkpoint(args.run, args.update, args.output)
    except (OSError, ValueError, KeyError, RuntimeError, EOFError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
