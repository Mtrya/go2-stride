import numpy as np
import torch

from go2_stride.genesis.terrain import HEIGHT_PROBES_M
from go2_stride.interface import ACTION_SIZE, ControlConfig, joint_targets_torch, observation_torch
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.rl.symmetry import Go2SagittalReflection


def test_reflected_joint_targets_mirror_mujoco_feet() -> None:
    control = ControlConfig()
    action = torch.linspace(-0.9, 1.2, ACTION_SIZE)
    reflection = Go2SagittalReflection(control, action)
    sim = Go2MuJoCoSim()

    def foot_centers(actions):
        angles = joint_targets_torch(actions, control)
        targets = dict(zip(control.joint_names, angles.tolist(), strict=True))
        sim.reset_to_standing(targets)
        return np.array([sim.data.geom(foot).xpos for foot in ("FL", "FR", "RL", "RR")])

    feet = foot_centers(action)
    reflected = foot_centers(reflection.joints(action))
    np.testing.assert_allclose(reflected, feet[[1, 0, 3, 2]] * (1, -1, 1), atol=1e-7)
    torch.testing.assert_close(reflection.joints(reflection.joints(action)), action)


def test_reflected_observation_preserves_polar_and_axial_coordinates() -> None:
    control = ControlConfig()
    position = torch.linspace(-1.1, 0.6, ACTION_SIZE)
    velocity = torch.linspace(-0.5, 0.9, ACTION_SIZE)
    previous_action = torch.linspace(-0.6, 0.9, ACTION_SIZE)
    reflection = Go2SagittalReflection(control, position, HEIGHT_PROBES_M)
    command = torch.tensor([0.5, 0.25, 0.4])
    angular_velocity = torch.tensor([0.2, -0.3, 0.4])
    quaternion = torch.tensor([0.96, 0.2, -0.1, 0.12])
    quaternion = quaternion / quaternion.norm()
    actor = observation_torch(
        command, quaternion, angular_velocity, position, velocity, previous_action, control
    )
    expected = observation_torch(
        command * torch.tensor([1, -1, -1]),
        quaternion * torch.tensor([1, -1, 1, -1]),
        angular_velocity * torch.tensor([-1, 1, -1]),
        reflection.joints(position),
        reflection.joints(velocity),
        reflection.joints(previous_action),
        control,
    )
    torch.testing.assert_close(reflection.actor(actor), expected)
    local_velocity = torch.tensor([0.5, 0.2, -0.03])
    heights = torch.linspace(-0.2, 0.1, len(HEIGHT_PROBES_M))
    critic = torch.cat((actor, local_velocity, heights))
    expected_critic = torch.cat(
        (
            expected,
            local_velocity * torch.tensor([1, -1, 1]),
            heights.reshape(-1, 3).flip(-1).flatten(),
        )
    )
    torch.testing.assert_close(reflection.critic(critic), expected_critic)
    torch.testing.assert_close(reflection.critic(reflection.critic(critic)), critic)
