"""Pinned Unitree Go2 MuJoCo Menagerie asset fetcher and cache."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

MUJOCO_MENAGERIE_REPO = "https://github.com/google-deepmind/mujoco_menagerie.git"
MUJOCO_MENAGERIE_COMMIT = "79a68d43c43bf2a2b281495be4c0fe7759506db2"
MUJOCO_MENAGERIE_SUBDIR = "unitree_go2"


def default_cache_root() -> Path:
    """Return the root cache directory for downloaded robot assets."""
    override = os.environ.get("GO2_STRIDE_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return base / "go2-stride"


def ensure_go2_menagerie_dir(cache_root: Path | None = None) -> Path:
    """Return the local ``unitree_go2`` directory, fetching only that subdir if absent."""
    root = default_cache_root() if cache_root is None else Path(cache_root)
    target_dir = root / "mujoco_menagerie" / MUJOCO_MENAGERIE_COMMIT / MUJOCO_MENAGERIE_SUBDIR
    scene_file = target_dir / "scene.xml"
    go2_file = target_dir / "go2.xml"
    if scene_file.is_file() and go2_file.is_file():
        return target_dir

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="go2-menagerie-", dir=target_dir.parent) as tmp:
        tmp_repo = Path(tmp) / "repo"
        subprocess.run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "--sparse",
                MUJOCO_MENAGERIE_REPO,
                str(tmp_repo),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(tmp_repo), "sparse-checkout", "set", MUJOCO_MENAGERIE_SUBDIR],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(tmp_repo), "checkout", MUJOCO_MENAGERIE_COMMIT],
            check=True,
        )
        fetched = tmp_repo / MUJOCO_MENAGERIE_SUBDIR
        if not (fetched / "scene.xml").is_file():
            raise FileNotFoundError(
                f"Expected {MUJOCO_MENAGERIE_SUBDIR}/scene.xml at commit {MUJOCO_MENAGERIE_COMMIT}"
            )
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.move(str(fetched), str(target_dir))

    return target_dir


def default_go2_scene_path(cache_root: Path | None = None) -> Path:
    """Return the path to the cached Unitree Go2 MuJoCo Menagerie ``scene.xml``."""
    return ensure_go2_menagerie_dir(cache_root=cache_root) / "scene.xml"
