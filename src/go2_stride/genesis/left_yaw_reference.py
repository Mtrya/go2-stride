"""Load fixed Go2 actor references for the left-turn state-window comparison."""

from pathlib import Path

import numpy as np

from go2_stride.genesis.actor_reference import actor_replay, read_actor_reference
from go2_stride.rl.policy import ActorCritic
from go2_stride.rl.ppo import ActorReplay


def left_yaw_references(
    folder: Path, policy: ActorCritic, sustained: bool, seed: int
) -> tuple[tuple[ActorReplay, ...], dict]:
    """Build two left-turn banks and two fixed baselines with independent sampling."""
    records = {}
    hashes = {}
    for name in ("turn-left", "turn-right", "obstacles-55mm"):
        observations, actions, time, hashes[name] = read_actor_reference(
            folder / f"{name}.npz", with_time=True
        )
        records[name] = (observations, actions, time)

    left_obs, left_actions, time = records["turn-left"]
    entry = (time > 1.0 + 1e-9) & (time <= 1.5 + 1e-9)
    remaining = (time > 1.5 + 1e-9) & (time <= 7.0 + 1e-9)
    second = remaining if sustained else entry
    if np.count_nonzero(entry) != 25 or np.count_nonzero(remaining) != 275:
        raise ValueError("Expected a six-second Go2 reference turn after a one-second stop")
    banks = (
        ("left_entry", left_obs[entry], left_actions[entry]),
        ("left_second", left_obs[second], left_actions[second]),
        ("right_turn", *records["turn-right"][:2]),
        ("obstacle", *records["obstacles-55mm"][:2]),
    )
    replays = tuple(
        actor_replay(
            policy, name, observations, actions, batch_size=64, weight=0.25, seed=seed + index
        )
        for index, (name, observations, actions) in enumerate(banks)
    )
    manifest = {
        "left_second": "sustained" if sustained else "entry",
        "source_sha256": hashes,
        "banks": {
            replay.name: {
                "frames": len(replay.actions),
                "batch_size": replay.batch_size,
                "weight": replay.weight,
            }
            for replay in replays
        },
    }
    return replays, manifest
