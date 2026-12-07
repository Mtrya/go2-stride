import numpy as np
import pytest
import torch

from go2_stride.interface import COMMAND_LIMITS, ControlConfig
from go2_stride.mujoco.control import MuJoCoPolicy
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.mujoco.teleop import gamepad_command
from go2_stride.rl.policy import ActorCritic, load_policy, save_policy


def test_gamepad_preserves_three_independent_axes_and_center() -> None:
    np.testing.assert_array_equal(gamepad_command(-0.1, 0, 0.08), np.zeros(3))
    np.testing.assert_allclose(gamepad_command(-0.55, -1.0, 0.325), (1.0, 0.25, -0.375))
    np.testing.assert_allclose(gamepad_command(2, -2, -2), np.array(COMMAND_LIMITS) * (1, -1, 1))
    np.testing.assert_allclose(gamepad_command(0, -1, 0, 1.5), (1.5, 0, 0))
    np.testing.assert_allclose(gamepad_command(0, 1, 0, 1.5), (-1, 0, 0))


@pytest.mark.parametrize("speed_limit", (1.0, 1.5))
def test_held_combined_commands_reach_the_actor_after_torso_contact(tmp_path, speed_limit) -> None:
    control = ControlConfig(forward_speed_limit_m_s=speed_limit)
    checkpoint = tmp_path / "standing.pt"
    source = ActorCritic()
    with torch.no_grad():
        for parameter in source.actor.parameters():
            parameter.zero_()
    save_policy(checkpoint, source, control)
    policy, recovered = load_policy(checkpoint)
    sim = Go2MuJoCoSim()
    controller = MuJoCoPolicy(sim, policy, recovered)
    controller.reset(base_pos_m=(0.0, 0.0, 0.04))
    assert sim.base_has_external_contact()

    observations = []

    def capture_input(_network, args):
        observations.append(args[0][:3].cpu().numpy().copy())

    hook = policy.actor.register_forward_pre_hook(capture_input)
    try:
        for _ in range(5):
            telemetry = controller.step(np.array([1.5, -0.7, 1.9]))
            assert telemetry.is_finite
    finally:
        hook.remove()

    limits = (speed_limit, -0.5, 1.5)
    np.testing.assert_allclose(observations, np.tile(limits, (5, 1)))
    np.testing.assert_allclose(controller.command, limits)
    assert telemetry.sim_time_s >= 0.1 - 1e-9
