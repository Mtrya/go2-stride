"""One-off Genesis and MuJoCo verification with the published window policy."""

import json
import subprocess
from pathlib import Path

import torch

from go2_stride.mujoco.eval import CommandSegment, evaluate_checkpoint_in_mujoco
from go2_stride.rl.policy import load_policy

CHECKPOINT = Path(__file__).with_name("forward_init_fixture") / "policy-0100.pt"


def test_forward_height_cpu_update_and_replay(tmp_path, capsys):
    output = tmp_path / "forward-height"
    with capsys.disabled():
        subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "--extra",
                "genesis",
                "go2-genesis-train",
                "--device",
                "cpu",
                "--seed",
                "1",
                "--num-envs",
                "4",
                "--rollout-steps",
                "8",
                "--iterations",
                "1",
                "--config",
                "configs/rough-terrain-forward-height.toml",
                "--init-policy",
                str(CHECKPOINT),
                "--actor-history",
                "window",
                "--history-size",
                "6",
                "--init-forward-height",
                "--output",
                str(output),
            ],
            check=True,
        )
    checkpoint = output / "policy-0001.pt"
    policy, _ = load_policy(checkpoint)
    assert len(policy.config.forward_height_probes_m) == 12
    first_layer = policy.actor.network[0].weight.unflatten(1, (6, 57))
    assert torch.count_nonzero(first_layer[..., 45:]) > 0
    assert torch.count_nonzero(policy.critic[0].weight[:, 45:57]) > 0
    result, trajectory = evaluate_checkpoint_in_mujoco(
        checkpoint,
        (CommandSegment(0.6, 0, 0, 0), CommandSegment(1.4, 0.5, 0, 0)),
    )
    assert result.finite and not result.fell
    assert len(trajectory) == result.completed_steps == 100
    with capsys.disabled():
        print(
            "GO2_FORWARD_INIT",
            json.dumps(
                {
                    "actor_probe_weights_updated": int(torch.count_nonzero(first_layer[..., 45:])),
                    "critic_probe_weights_updated": int(
                        torch.count_nonzero(policy.critic[0].weight[:, 45:57])
                    ),
                    "mujoco_steps": result.completed_steps,
                    "mujoco_final_base_x_m": result.final_base_pos_m[0],
                }
            ),
        )
