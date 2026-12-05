"""Compare direct and reflected yaw corrections on the same startup stop policy."""

import argparse
import json
from pathlib import Path

import torch
from collection import evaluate
from local_replay import extra_cases, load_bundle
from startup_replay import StartupStopActor
from yaw_replay import yaw_weight

from go2_stride.interface import ACTION_SIZE, OBSERVATION_SIZE
from go2_stride.rl.policy import load_policy

MIRROR_LEG = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}
VECTOR_SIGNS = (1, -1, -1, -1, 1, -1, 1, -1, 1)
ARMS = ("baseline", "direct-yaw", "mirrored-yaw")
TRANSLATION_LIMIT_M_S = 0.20


class Reflection(torch.nn.Module):
    """Apply the Go2 sagittal reflection to observations and raw actions."""

    def __init__(self, source, control):
        super().__init__()
        self.source = source
        self.config = source.config
        order, signs = [], []
        for name in control.joint_names:
            leg, joint = name.split("_", 1)
            order.append(control.joint_names.index(f"{MIRROR_LEG[leg]}_{joint}"))
            signs.append(-1 if joint == "hip_joint" else 1)
        self.register_buffer("action_index", torch.tensor(order))
        self.register_buffer("action_sign", torch.tensor(signs))
        self.register_buffer(
            "obs_index",
            torch.tensor([*range(9), *(j + 9 + i * ACTION_SIZE for i in range(3) for j in order)]),
        )
        self.register_buffer("obs_sign", torch.tensor((*VECTOR_SIGNS, *signs, *signs, *signs)))
        nominal = torch.tensor(control.nominal_joint_pos_rad)
        torch.testing.assert_close(self.reflect_action(nominal), nominal)

    def reflect_action(self, action):
        return action[..., self.action_index] * self.action_sign

    def reflect_obs(self, obs):
        return obs[..., self.obs_index] * self.obs_sign

    def actor_step(self, obs, state):
        mean, state = self.source.actor_step(self.reflect_obs(obs), state)
        return self.reflect_action(mean), state


class YawCorrection(torch.nn.Module):
    def __init__(self, base, left, right, control):
        super().__init__()
        self.base, self.left, self.right = base, left, right
        self.config = base.config
        self.scales = control.observation_scales.command

    def initial_actor_state(self):
        return self.base.initial_actor_state()

    def blend_weight(self, vx, vy, wz):
        return yaw_weight(vx, vy, wz, TRANSLATION_LIMIT_M_S)

    def actor_step(self, obs, state):
        base, state = self.base.actor_step(obs, state)
        vx, vy, wz = [x / scale for x, scale in zip(obs[:3].tolist(), self.scales, strict=True)]
        weight = self.blend_weight(vx, vy, wz)
        if weight == 0:
            return base, state
        specialist = self.left if wz > 0 else self.right
        mean, _ = specialist.actor_step(obs, None)
        if weight == 1:
            return mean, state
        mixed = base.tanh().lerp(mean.tanh(), weight)
        limit = 1 - torch.finfo(mixed.dtype).eps
        return mixed.clamp(-limit, limit).atanh(), state


@torch.no_grad()
def verify_reflection(left, reflection):
    generator = torch.Generator().manual_seed(99)
    obs = torch.randn(64, OBSERVATION_SIZE, generator=generator)
    signs = obs.new_tensor(VECTOR_SIGNS)
    torch.testing.assert_close(reflection.reflect_obs(obs)[:, :9], obs[:, :9] * signs)
    for name, joint in enumerate(("hip", "thigh", "calf")):
        marker = obs.new_zeros(ACTION_SIZE)
        marker[name] = 1.0
        expected = obs.new_zeros(ACTION_SIZE)
        expected[3 + name] = -1.0 if joint == "hip" else 1.0
        assert torch.equal(reflection.reflect_action(marker), expected)
    assert torch.equal(reflection.reflect_obs(reflection.reflect_obs(obs)), obs)
    action, _ = left.actor_step(obs, None)
    assert torch.equal(reflection.reflect_action(reflection.reflect_action(action)), action)
    doubled, _ = reflection.actor_step(reflection.reflect_obs(obs), None)
    torch.testing.assert_close(doubled, reflection.reflect_action(action), rtol=0, atol=0)
    return len(obs)


def main(fixture, output, smoke):
    torch.set_num_threads(4)
    policy, control = load_bundle(fixture / "narrow.pt")
    left, left_control = load_policy(fixture / "turn-left.pt")
    right, right_control = load_policy(fixture / "turn-right.pt")
    assert left_control == right_control == control
    assert all(
        actor.config.actor_history == "none"
        and actor.config.actor_obs_size == OBSERVATION_SIZE
        and not actor.config.forward_height_probes_m
        for actor in (left, right)
    )
    mirrored = Reflection(left, control).eval()
    base = StartupStopActor(policy, control.period_s, 0.0).eval()
    models = {
        "baseline": base,
        "direct-yaw": YawCorrection(base, left, right, control).eval(),
        "mirrored-yaw": YawCorrection(base, left, mirrored, control).eval(),
    }
    assert tuple(models) == ARMS
    output.mkdir()
    manifest = {
        "reflection_probes": verify_reflection(left, mirrored),
        "translation_limit_m_s": TRANSLATION_LIMIT_M_S,
    }
    (output / "config.json").write_text(json.dumps(manifest, indent=2) + "\n")
    evaluate(models, control, output, smoke, extra_flat=extra_cases(smoke))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.fixture, args.output, args.smoke)
