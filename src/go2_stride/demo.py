"""Load a Go2 demo, record live input, or replay a recorded session."""

from __future__ import annotations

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
from typing import TYPE_CHECKING

from go2_stride.assets import MUJOCO_MENAGERIE_COMMIT, default_cache_root

if TYPE_CHECKING:
    from go2_stride.mujoco.eval import CommandSegment
MANIFEST = Path(__file__).with_name("demo_presets.toml")
REPOSITORY = "Mtrya/go2-stride"
LATEST_MARKER = "go2-demo.json"
STANDARD_TERRAINS = ("flat", "ramp", "stairs", "obstacles")
ROUGH_TERRAINS = ("rough", "rubble")
TERRAINS = (*STANDARD_TERRAINS, *ROUGH_TERRAINS)
TERRAIN_SPLITS = ("development", "held-out", "exploration", "rough-development", "rough-held-out")


@dataclass(frozen=True)
class Preset:
    release_tag: str
    asset: str
    checkpoint: str
    sha256: str
    terrain: str
    description: str
    split: str = "development"

    def __post_init__(self) -> None:
        if self.terrain not in TERRAINS:
            raise ValueError(f"Unknown preset terrain: {self.terrain}")
        if self.split not in TERRAIN_SPLITS:
            raise ValueError(f"Unknown preset split: {self.split}")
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
    aliases = manifest.get("aliases", {})
    if default not in presets or {"default", "latest"} & (presets.keys() | aliases.keys()):
        raise ValueError("The default alias must point to a named preset")
    if presets.keys() & aliases.keys() or any(target not in presets for target in aliases.values()):
        raise ValueError("Every policy alias must point to a named preset")
    presets.update({name: presets[target] for name, target in aliases.items()})
    return default, presets


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class LatestUnavailable(RuntimeError):
    """The newest demo release could not be resolved from GitHub."""


def _gh() -> str:
    gh = shutil.which("gh")
    if gh is None:
        raise LatestUnavailable(
            "install GitHub CLI and authenticate with gh auth login "
            "to resolve the latest demo preset"
        )
    return gh


def _gh_json(gh: str, *arguments: str) -> object:
    completed = subprocess.run([gh, *arguments], check=True, capture_output=True, text=True)
    return json.loads(completed.stdout)


def _download_marker(gh: str, tag: str, destination: Path) -> dict:
    subprocess.run(
        [
            gh,
            "release",
            "download",
            tag,
            "--repo",
            REPOSITORY,
            "--pattern",
            LATEST_MARKER,
            "--output",
            str(destination),
        ],
        check=True,
    )
    return json.loads(destination.read_text(encoding="utf-8"))


def resolve_latest(cache: Path) -> Preset:
    """Resolve the newest release that carries a demo marker asset."""
    gh = _gh()
    releases = _gh_json(gh, "api", f"repos/{REPOSITORY}/releases?per_page=100")
    if not isinstance(releases, list):
        raise LatestUnavailable("GitHub returned a non-list release payload")
    ordered = sorted(
        (
            release
            for release in releases
            if isinstance(release, dict)
            and not release.get("draft")
            and not release.get("prerelease")
        ),
        key=lambda release: release.get("published_at") or "",
        reverse=True,
    )
    for release in ordered:
        assets = release.get("assets") or ()
        if not any(
            isinstance(asset, dict) and asset.get("name") == LATEST_MARKER for asset in assets
        ):
            continue
        tag = release.get("tag_name")
        if not isinstance(tag, str):
            continue
        with TemporaryDirectory() as scratch:
            marker = _download_marker(gh, tag, Path(scratch) / LATEST_MARKER)
        try:
            preset = Preset(release_tag=tag, **marker)
        except (TypeError, ValueError) as error:
            raise LatestUnavailable(f"invalid {LATEST_MARKER} on {tag}: {error}") from error
        cached = cache / "latest.json"
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(
            json.dumps({"release_tag": tag, "published_at": release.get("published_at"), **marker}),
            encoding="utf-8",
        )
        return preset
    raise LatestUnavailable(f"no release carries a {LATEST_MARKER} marker")


def cached_latest(cache: Path) -> Preset | None:
    """Return the last successfully resolved latest preset, if any."""
    path = cache / "latest.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        tag = data.pop("release_tag")
        data.pop("published_at", None)
        return Preset(release_tag=tag, **data)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def latest_or_fallback(cache: Path, fallback: Preset) -> tuple[Preset, str]:
    """Prefer the newest marked release, then its cache, then the pinned preset."""
    try:
        preset = resolve_latest(cache)
        return preset, f"Resolved latest demo release {preset.release_tag}"
    except (LatestUnavailable, OSError, subprocess.SubprocessError) as error:
        cached = cached_latest(cache)
        if cached is not None:
            return cached, (
                f"Latest demo release unavailable ({error}); using cached {cached.release_tag}"
            )
        return fallback, (
            f"Latest demo release unavailable ({error}); using pinned {fallback.release_tag}"
        )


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
        if archive.suffix == ".pt":
            if preset.checkpoint != preset.asset:
                raise ValueError("A standalone checkpoint must match its release filename")
            archive.replace(checkpoint)
        else:
            extract_checkpoint(preset, archive, checkpoint)
        if digest(checkpoint) != preset.sha256:
            raise ValueError(f"Checkpoint digest mismatch for preset {preset.release_tag}")
        checkpoint.replace(cached)
    return cached


def extract_checkpoint(preset: Preset, archive: Path, checkpoint: Path) -> None:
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


def terrain_recipe(
    kind: str,
    split: str,
    *,
    stair_descent: bool = True,
    continuous_stair_top: bool = False,
    original_contacts: bool = False,
) -> dict:
    from go2_stride.mujoco.terrain import TERRAIN_SETS

    parameters, seed = TERRAIN_SETS[split]
    recipe = {
        "terrain": kind,
        "split": split,
        "seed": seed,
        "parameters": asdict(parameters),
        "menagerie_commit": MUJOCO_MENAGERIE_COMMIT,
    }
    if kind == "stairs":
        if stair_descent:
            recipe["stair_descent"] = True
        if continuous_stair_top:
            recipe["continuous_stair_top"] = True
        elif not original_contacts:
            recipe["overlapping_stairs"] = True
    if kind in ROUGH_TERRAINS and not original_contacts:
        recipe["foot_contact_time_s"] = 0.005
    return recipe


def prepare_scene(cache: Path, recipe: dict) -> Path:
    from go2_stride.mujoco.terrain import generate_terrain

    kind, split = recipe["terrain"], recipe["split"]
    if kind not in TERRAINS or split not in TERRAIN_SPLITS:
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
            staging,
            kind,
            split,
            seed=recipe["seed"],
            parameter_overrides=recipe["parameters"],
            # Recordings made before stepped exits used the vertical drop.
            stair_descent=recipe.get("stair_descent", False),
            continuous_stair_top=recipe.get("continuous_stair_top", False),
            overlapping_stairs=recipe.get("overlapping_stairs", False),
            foot_contact_time_s=recipe.get("foot_contact_time_s"),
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
    from go2_stride.mujoco.eval import CommandSegment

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
    from go2_stride.mujoco.eval import (
        evaluate_policy_in_mujoco,
        route_completed,
        save_foot_trajectory_csv,
        save_trajectory_csv,
    )
    from go2_stride.rl.policy import load_policy

    metadata = json.loads((directory / "session.json").read_text(encoding="utf-8"))
    checkpoint = directory / "policy.pt"
    if digest(checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError("The session's checkpoint has changed since recording")
    policy, control = load_policy(checkpoint)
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


def live_demo(checkpoint: Path, arguments: list[str]) -> int:
    from go2_stride.mujoco import teleop

    return teleop.main([str(checkpoint), *arguments])


def smoke_demo(checkpoint: Path, scene_dirs: list[Path], steps: int) -> None:
    from go2_stride.mujoco.control import MuJoCoPolicy
    from go2_stride.mujoco.sim import Go2MuJoCoSim
    from go2_stride.rl.policy import load_policy

    policy, control = load_policy(checkpoint)
    for scene_dir in scene_dirs:
        controller = MuJoCoPolicy(Go2MuJoCoSim(scene_dir / "scene.xml"), policy, control)
        for _ in range(steps):
            state = controller.step((0.0, 0.0, 0.0))
        if not state.is_finite:
            raise RuntimeError(f"Nonfinite simulation on {scene_dir.name}")
        print(f"{scene_dir.name}: {steps} finite control steps")


def terrain_order(start: str, split: str) -> list[str]:
    kinds = TERRAINS if split.startswith("rough-") or start in ROUGH_TERRAINS else STANDARD_TERRAINS
    return [start, *(terrain for terrain in kinds if terrain != start)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="List the available policy presets")
    mode.add_argument(
        "--policy", "--preset", dest="preset", help="Load a policy preset (default: latest)"
    )
    mode.add_argument("--checkpoint", type=Path, help="Use a local policy checkpoint")
    mode.add_argument("--replay", type=Path, help="Render a recorded session without a live viewer")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="Override the preset list")
    parser.add_argument(
        "--terrain", choices=(*TERRAINS, "slope"), help="Set the first live terrain"
    )
    parser.add_argument("--split", choices=TERRAIN_SPLITS)
    parser.add_argument(
        "--stair-exit",
        choices=("steps", "drop"),
        help="Leave the stair platform via steps (default) or the original vertical drop",
    )
    parser.add_argument(
        "--continuous-stair-top",
        action="store_true",
        help="Join just the highest tread and landing, leaving lower treads separate",
    )
    parser.add_argument(
        "--original-contacts",
        action="store_true",
        help="Use the original separate stair boxes and 20 ms foot contacts on heightfields",
    )
    parser.add_argument("--gamepad", type=int, choices=range(1, 17), default=1)
    parser.add_argument(
        "--record",
        "--session-dir",
        dest="session_dir",
        type=Path,
        help="Save live input to a new directory",
    )
    parser.add_argument(
        "--smoke-steps", type=int, help="Run this many headless steps on each scene"
    )
    parser.add_argument(
        "--output", type=Path, help="New replay directory (default: SESSION/replay)"
    )
    parser.add_argument("--no-video", action="store_true", help="Replay to metrics and CSV only")
    args = parser.parse_args(argv)
    cache = default_cache_root() / "demo"

    try:
        if args.smoke_steps is not None and (
            args.smoke_steps < 1 or args.replay or args.list or args.session_dir
        ):
            parser.error("--smoke-steps requires a positive count and a live policy selection")
        if args.replay:
            if args.stair_exit:
                parser.error("--replay uses the recorded stair exit")
            if args.continuous_stair_top:
                parser.error("--replay uses the recorded stair top")
            if args.original_contacts:
                parser.error("--replay uses the recorded contact settings")
            replay_session(
                args.replay, args.output or args.replay / "replay", cache, not args.no_video
            )
            return 0
        if args.output or args.no_video:
            parser.error("--output and --no-video require --replay")
        requested = "ramp" if args.terrain == "slope" else args.terrain
        start = requested or "flat"
        split = args.split or "development"
        label = "Local checkpoint"
        if args.checkpoint:
            checkpoint = args.checkpoint.resolve(strict=True)
            source = str(checkpoint)
        else:
            default, presets = load_presets(args.manifest)
            dynamic = args.preset in (None, "default", "latest")
            if args.list:
                latest, note = latest_or_fallback(cache, presets[default])
                suffix = "" if note.startswith("Resolved") else " (fallback)"
                print(f"latest{suffix} -> {latest.release_tag} ({latest.checkpoint})")
                print(note)
                print(f"pinned -> {default}")
                print(f"Terrains: {', '.join(TERRAINS)} (slope = ramp)")
                for name, preset in presets.items():
                    print(f"{name} ({preset.terrain}, {preset.release_tag}) — {preset.description}")
                return 0
            if dynamic:
                preset, note = latest_or_fallback(cache, presets[default])
                label = "latest"
                print(note)
            else:
                name = args.preset
                if name not in presets:
                    parser.error(f"Unknown preset {name!r}. Use --list to see available presets.")
                preset = presets[name]
                label = name
            checkpoint = preset_checkpoint(preset, cache)
            source = f"{REPOSITORY}@{preset.release_tag} ({preset.checkpoint})"
            start = requested or preset.terrain
            split = args.split or preset.split
            print(preset.description)
        print(f"Policy: {label} ({source})")
        print(f"SHA-256: {digest(checkpoint)}")
        print("Keyboard W/S forward, A/D lateral, Q/E turn, Shift precision.")
        print("Gamepad left/right sticks drive. Space/A stop, R/X reset, Tab/Y switch, Esc exit.")
        print("Use number keys or gamepad shoulders to shift. Hold C/B to crouch when supported.")
        print("Use --record DIRECTORY to save a session for video replay.")
        recipes = [
            terrain_recipe(
                terrain,
                split,
                stair_descent=args.stair_exit != "drop",
                continuous_stair_top=args.continuous_stair_top,
                original_contacts=args.original_contacts,
            )
            for terrain in terrain_order(start, split)
        ]
        scene_dirs = [prepare_scene(cache, recipe) for recipe in recipes]
        if args.smoke_steps is not None:
            smoke_demo(checkpoint, scene_dirs, args.smoke_steps)
            return 0
        live = ["--gamepad", str(args.gamepad)]
        for path in scene_dirs:
            live.extend(("--terrain-dir", str(path)))
        if args.session_dir:
            checkpoint = record_session(args.session_dir, checkpoint, source, recipes)
            live.extend(("--trace-out", str(args.session_dir / "trace.jsonl")))
        return live_demo(checkpoint, live)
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
