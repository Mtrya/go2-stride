"""Load archived deterministic Go2 observations and actions for PPO actor supervision."""

import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch

from go2_stride.interface import ACTION_SIZE, OBSERVATION_SIZE
from go2_stride.rl.policy import ActorCritic
from go2_stride.rl.ppo import ActorReplay


def read_actor_reference(
    path: Path, *, observation_size: int = OBSERVATION_SIZE, with_time: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, str]:
    with path.open("rb") as stream:
        sha256 = file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            observations, actions = archive["observations"], archive["actions"]
            time = archive["time_s"] if with_time else None
    if (
        observations.ndim != 2
        or not len(observations)
        or observations.shape[1] != observation_size
        or actions.shape != (len(observations), ACTION_SIZE)
        or not np.isfinite(observations).all()
        or not np.isfinite(actions).all()
        or not (np.abs(actions) <= 1).all()
    ):
        raise ValueError(
            f"Invalid Go2 reference arrays in {path} (expected {observation_size} inputs)"
        )
    if time is not None and (
        time.shape != (len(observations),)
        or not np.isfinite(time).all()
        or not (np.diff(time) > 0).all()
    ):
        raise ValueError(f"Invalid Go2 reference timestamps in {path}")
    return observations, actions, time, sha256


def actor_replay(
    policy: ActorCritic,
    name: str,
    observations: np.ndarray,
    actions: np.ndarray,
    batch_size: int,
    weight: float,
    seed: int,
) -> ActorReplay:
    parameter = next(policy.parameters())
    return ActorReplay(
        name,
        parameter.new_tensor(observations),
        parameter.new_tensor(actions),
        batch_size,
        weight,
        torch.Generator(device=parameter.device).manual_seed(seed),
    )


def configured_actor_references(
    recipe: Path, policy: ActorCritic, seed: int
) -> tuple[tuple[ActorReplay, ...], dict]:
    groups = json.loads(recipe.read_text())
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Actor reference recipe must contain a mapping of named references")
    replays = []
    manifest = {}
    for index, (name, group) in enumerate(groups.items()):
        if not isinstance(group, dict) or set(group) != {"file", "batch_size", "weight"}:
            raise ValueError(f"Actor reference {name} requires file, batch_size, and weight")
        batch_size = group["batch_size"]
        weight = group["weight"]
        if (
            not isinstance(group["file"], str)
            or type(batch_size) is not int
            or batch_size <= 0
            or not isinstance(weight, (int, float))
            or not np.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError(f"Invalid file, batch size, or weight for actor reference {name}")
        observations, actions, _, sha256 = read_actor_reference(
            recipe.parent / group["file"], observation_size=policy.config.actor_obs_size
        )
        replays.append(
            actor_replay(policy, name, observations, actions, batch_size, weight, seed + index)
        )
        manifest[name] = {"sha256": sha256, "frames": len(actions), **group}
    return tuple(replays), {"banks": manifest}
