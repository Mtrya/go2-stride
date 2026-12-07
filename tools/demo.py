"""Load a Go2 demo, record live input, or replay a recorded session."""

import argparse
import json
import re
import shutil
import subprocess
import tarfile
import tomllib
import zipfile
from dataclasses import asdict, dataclass
from hashlib import file_digest, sha256
from itertools import groupby
from math import isclose, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from go2_stride.assets import MUJOCO_MENAGERIE_COMMIT, default_cache_root
from go2_stride.mujoco import teleop
from go2_stride.mujoco.eval import (
    CommandSegment,
    evaluate_policy_in_mujoco,
    route_completed,
    save_foot_trajectory_csv,
    save_trajectory_csv,
)
from go2_stride.mujoco.policy import load_mujoco_policy
from go2_stride.mujoco.terrain import (
    KINDS,
    ROUGH_KINDS,
    STANDARD_KINDS,
    TERRAIN_SETS,
    generate_terrain,
)

MANIFEST = Path(__file__).resolve().parents[1] / "configs" / "demo" / "presets.toml"
REPOSITORY = "Mtrya/go2-stride"


@dataclass(frozen=True)
class Preset:
    release_tag: str
    asset: str
    checkpoint: str
    sha256: str
    terrain: str
    description: str

    def __post_init__(self) -> None:
        if self.terrain not in KINDS:
            raise ValueError(f"Unknown preset terrain: {self.terrain}")
        if not re.fullmatch(r"[a-f0-9]{64}", self.sha256):
            raise ValueError("The preset must provide a lowercase SHA-256 checkpoint digest")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", self.asset):
            raise ValueError("A preset asset must be an exact filename")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", self.release_tag):
            raise ValueError("Invalid preset release tag")


def load_presets(path: Path) -> tuple[str, dict[str, Preset]]:
    with path.open("rb") as stream:
        manifest = tomllib.load(stream)
    presets = {name: Preset(**definition) for name, definition in manifest["presets"].items()}
    default = manifest["default"]
    if default not in presets or "default" in presets:
        raise ValueError("The default alias must point to a named preset")
    return default, presets


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def download_release(preset: Preset, archive: Path) -> None:
    """Use the operator's existing GitHub CLI login for private releases."""
    gh = shutil.which("gh")
    if gh is None:
        raise RuntimeError(
            "Install GitHub CLI and authenticate with gh auth login to fetch presets"
        )
    subprocess.run(
        [
            gh,
            "release",
            "download",
            preset.release_tag,
            "--repo",
            REPOSITORY,
            "--pattern",
            preset.asset,
            "--output",
            str(archive),
        ],
        check=True,
    )


def preset_checkpoint(preset: Preset, cache: Path) -> Path:
    directory = cache / "checkpoints"
    cached = directory / f"{preset.sha256}.pt"
    if cached.is_file() and digest(cached) == preset.sha256:
        return cached
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as scratch:
        archive = Path(scratch) / preset.asset
        checkpoint = Path(scratch) / "policy.pt"
        download_release(preset, archive)
        with checkpoint.open("xb") as destination:
            if archive.suffix == ".zip":
                with zipfile.ZipFile(archive) as source, source.open(preset.checkpoint) as member:
                    shutil.copyfileobj(member, destination)
            else:
                with tarfile.open(archive) as source:
                    member = source.getmember(preset.checkpoint)
                    if not member.isfile():
                        raise ValueError("The preset checkpoint must be a regular archive member")
                    with source.extractfile(member) as contents:
                        shutil.copyfileobj(contents, destination)
        if digest(checkpoint) != preset.sha256:
            raise ValueError(f"Checkpoint digest mismatch for preset {preset.release_tag}")
        checkpoint.replace(cached)
    return cached


def terrain_recipe(kind: str, split: str) -> dict:
    parameters, seed = TERRAIN_SETS[split]
    return {
        "terrain": kind,
        "split": split,
        "seed": seed,
        "parameters": asdict(parameters),
        "menagerie_commit": MUJOCO_MENAGERIE_COMMIT,
    }


def prepare_scene(cache: Path, recipe: dict) -> Path:
    kind, split = recipe["terrain"], recipe["split"]
    if kind not in KINDS or split not in TERRAIN_SETS:
        raise ValueError(f"Unknown scene: {kind} ({split})")
    if recipe["menagerie_commit"] != MUJOCO_MENAGERIE_COMMIT:
        raise ValueError("Use the Go2 Stride version that recorded this session's Menagerie model")
    scene_key = sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]
    parent = cache / "terrains" / split / scene_key
    target = parent / kind
    if (target / "scene.xml").is_file():
        return target
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as scratch:
        staging = Path(scratch) / kind
        generate_terrain(
            staging, kind, split, seed=recipe["seed"], parameter_overrides=recipe["parameters"]
        )
        try:
            staging.rename(target)
        except OSError:
            if not (target / "scene.xml").is_file():
                raise
    return target


def record_session(directory: Path, checkpoint: Path, source: str, recipes: list[dict]) -> Path:
    directory.mkdir(parents=True)
    local = directory / "policy.pt"
    shutil.copyfile(checkpoint, local)
    metadata = {"source": source, "checkpoint_sha256": digest(local), "scenes": recipes}
    (directory / "session.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return local


def trace_episodes(trace: Path):
    """Yield the consecutive episodes separated by terrain switches or resets."""
    with trace.open(encoding="utf-8") as stream:
        key, previous_time, episode = None, 0.0, []
        for line in stream:
            row = json.loads(line)
            current = (row["scene_index"], row["reset"])
            time = float(row["sim_time_s"])
            if episode and (current != key or time <= previous_time):
                yield key, episode
                episode = []
            episode.append(row)
            key, previous_time = current, time
        if episode:
            yield key, episode


def command_schedule(rows: list[dict], period_s: float) -> tuple[CommandSegment, ...]:
    commands = []
    for index, row in enumerate(rows, start=1):
        command = tuple(map(float, row["command"]))
        if len(command) != 3 or not all(map(isfinite, command)):
            raise ValueError("The session trace must contain three finite command axes per tick")
        if not isclose(float(row["sim_time_s"]), index * period_s, abs_tol=1e-7, rel_tol=0):
            raise ValueError("The session trace is missing a control tick")
        commands.append((*command, row.get("target_base_height_m")))
    return tuple(
        CommandSegment(period_s * sum(1 for _ in group), *command)
        for command, group in groupby(commands)
    )


def replay_session(directory: Path, output: Path, cache: Path, video: bool) -> None:
    metadata = json.loads((directory / "session.json").read_text(encoding="utf-8"))
    checkpoint = directory / "policy.pt"
    if digest(checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError("The session's checkpoint has changed since recording")
    policy, control = load_mujoco_policy(checkpoint)
    results = []
    scenes = metadata["scenes"]
    for (scene_index, reset), rows in trace_episodes(directory / "trace.jsonl"):
        if not 0 <= scene_index < len(scenes):
            raise ValueError(f"Unknown scene index in session trace: {scene_index}")
        scene_dir = prepare_scene(cache, scenes[scene_index])
        scenario = json.loads((scene_dir / "terrain.json").read_text())
        scenario["protocol"] = "custom"
        schedule = command_schedule(rows, control.period_s)
        if not results:
            output.mkdir(parents=True)
        name = f"{len(results) + 1:03d}-{scenes[scene_index]['terrain']}"
        video_path = output / f"{name}.mp4" if video else None
        feet = []
        clearance = [] if scenario["terrain"] in ("stairs", "obstacles") else None
        summary, trajectory = evaluate_policy_in_mujoco(
            policy,
            control,
            schedule,
            scene_dir / "scene.xml",
            stop_on_fall=False,
            foot_samples=feet,
            video_out=video_path,
            obstacle_clearance=clearance,
        )
        csv_path = output / f"{name}.csv"
        save_trajectory_csv(csv_path, trajectory)
        foot_path = output / f"{name}-feet.csv"
        save_foot_trajectory_csv(foot_path, feet)
        result = {
            "scene_index": scene_index,
            "reset": reset,
            "trajectory": csv_path.name,
            "foot_trajectory": foot_path.name,
            "video": video_path.name if video_path else None,
            **asdict(summary),
            "scenario": scenario,
            "route_completed": route_completed(
                trajectory,
                goal_x_m=scenario["route_goal_x_m"],
                half_width_m=scenario["route_half_width_m"],
            ),
        }
        if clearance is not None:
            result["obstacle_clearance"] = asdict(clearance[0])
        results.append(result)
    if not results:
        raise ValueError("The session trace contains no control ticks")
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="List the available policy presets")
    mode.add_argument("--preset", help="Load a release preset (default: default)")
    mode.add_argument("--checkpoint", type=Path, help="Use a local policy checkpoint")
    mode.add_argument("--replay", type=Path, help="Render a recorded session without a live viewer")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="Override the preset list")
    parser.add_argument("--terrain", choices=KINDS, help="Set the first live terrain")
    parser.add_argument("--split", choices=TERRAIN_SETS, default="development")
    parser.add_argument("--gamepad", type=int, choices=range(1, 17), default=1)
    parser.add_argument("--session-dir", type=Path, help="Save live input to a new directory")
    parser.add_argument(
        "--output", type=Path, help="New replay directory (default: SESSION/replay)"
    )
    parser.add_argument("--no-video", action="store_true", help="Replay to metrics and CSV only")
    args = parser.parse_args(argv)
    cache = default_cache_root() / "demo"

    try:
        if args.replay:
            replay_session(
                args.replay, args.output or args.replay / "replay", cache, not args.no_video
            )
            return 0
        if args.output or args.no_video:
            parser.error("--output and --no-video require --replay")
        start = args.terrain or "flat"
        if args.checkpoint:
            checkpoint = args.checkpoint.resolve(strict=True)
            source = str(checkpoint)
        else:
            default, presets = load_presets(args.manifest)
            if args.list:
                print(f"default -> {default}")
                for name, preset in presets.items():
                    print(f"{name} ({preset.terrain}, {preset.release_tag}) — {preset.description}")
                return 0
            name = default if args.preset in (None, "default") else args.preset
            if name not in presets:
                parser.error(f"Unknown preset {name!r}. Use --list to see available presets.")
            preset = presets[name]
            checkpoint = preset_checkpoint(preset, cache)
            source = f"{REPOSITORY}@{preset.release_tag} ({preset.checkpoint})"
            start = args.terrain or preset.terrain
            print(preset.description)
        kinds = KINDS if args.split.startswith("rough-") or start in ROUGH_KINDS else STANDARD_KINDS
        order = [start, *(terrain for terrain in kinds if terrain != start)]
        recipes = [terrain_recipe(terrain, args.split) for terrain in order]
        scene_dirs = [prepare_scene(cache, recipe) for recipe in recipes]
        print(f"Policy: {source}")
        print("Keyboard W/S forward, A/D lateral, Q/E turn, Shift precision.")
        print("Gamepad left/right sticks drive. Space/A stop, R/X reset, Tab/Y switch, Esc exit.")
        live = ["--gamepad", str(args.gamepad)]
        for path in scene_dirs:
            live.extend(("--terrain-dir", str(path)))
        if args.session_dir:
            checkpoint = record_session(args.session_dir, checkpoint, source, recipes)
            live.extend(("--trace-out", str(args.session_dir / "trace.jsonl")))
        return teleop.main([str(checkpoint), *live])
    except (
        KeyError,
        TypeError,
        ValueError,
        OSError,
        RuntimeError,
        tarfile.TarError,
        zipfile.BadZipFile,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
