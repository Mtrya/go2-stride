from types import SimpleNamespace

import torch

from go2_stride.genesis.env import Go2VelocityTracking
from go2_stride.interface import ControlConfig
from go2_stride.perception import mask_forward_scan


def test_probe_mask_replaces_only_selected_scan_values() -> None:
    observations = torch.tensor([[1.0, 0.28, 0.22], [2.0, 0.38, 0.32]])
    original = observations.clone()
    result = mask_forward_scan(
        observations, torch.tensor([0.3, 0.4]), torch.tensor([True, False]), 1
    )
    torch.testing.assert_close(result, torch.tensor([[1.0, 0.3, 0.3], [2.0, 0.38, 0.32]]))
    torch.testing.assert_close(observations, original)


def test_probe_dropout_keeps_proprioception_and_critic_inputs() -> None:
    env = Go2VelocityTracking.__new__(Go2VelocityTracking)
    env.control = ControlConfig()
    env.config = SimpleNamespace(base_height_target_m=0.25)
    env.state = SimpleNamespace(
        base_pos=torch.tensor([[0.0, 0.0, 0.3], [0.0, 0.0, 0.4]]),
        base_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2),
        base_omega=torch.zeros(2, 3),
        base_velocity=torch.zeros(2, 3),
        joint_pos=torch.tensor([env.control.nominal_joint_pos_rad] * 2),
        joint_vel=torch.zeros(2, 12),
    )
    env.commands = torch.zeros(2, 3)
    env.previous_action = torch.zeros(2, 12)
    env._forward_probes = torch.tensor([[0.25, 0.0], [0.40, 0.0]])
    env._forward_height_contrast_scale = 1.0
    env._height_scan_noise = None
    env.terrain = SimpleNamespace(
        height_at=lambda _: torch.tensor([[0.02, 0.08]] * 2),
        critic_heights=lambda *_: torch.zeros(2, 12),
    )
    env.episode_steps = torch.tensor([10, 16])
    assert not env.forward_probe_dropout_mask().any()
    reference, critic = env.observations()

    env._probe_dropout_start = torch.tensor([10, 10])
    env._probe_dropout_end = torch.tensor([16, 16])
    assert env.forward_probe_dropout_mask().tolist() == [True, False]
    actor, masked_critic = env.observations()
    torch.testing.assert_close(actor[:, :-2], reference[:, :-2], rtol=0, atol=0)
    torch.testing.assert_close(actor[0, -2:], torch.tensor([0.3, 0.3]), rtol=0, atol=0)
    torch.testing.assert_close(actor[1], reference[1], rtol=0, atol=0)
    torch.testing.assert_close(masked_critic, critic, rtol=0, atol=0)
    clean_actor, clean_critic = env.observations(perturb_actor=False)
    torch.testing.assert_close(clean_actor, reference, rtol=0, atol=0)
    torch.testing.assert_close(clean_critic, critic, rtol=0, atol=0)
