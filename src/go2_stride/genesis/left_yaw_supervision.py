"""Build frozen reflected action targets for left turns in a Go2 PPO rollout."""

from copy import deepcopy

import torch

from go2_stride.interface import ACTION_SIZE, OBSERVATION_SIZE, ControlConfig
from go2_stride.rl.policy import ActorCritic
from go2_stride.rl.ppo import ActorSupervision


class LeftYawSupervision:
    def __init__(self, source: ActorCritic, control: ControlConfig, weight: float) -> None:
        if (
            source.config.actor_history != "none"
            or source.config.actor_obs_size != OBSERVATION_SIZE
        ):
            raise ValueError("Left-yaw supervision requires a single Go2 proprioceptive frame")
        self.teacher = deepcopy(source).eval().requires_grad_(False)
        self.weight = weight
        parameter = next(source.parameters())
        opposite = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}
        names = control.joint_names
        order = [
            names.index(opposite[leg] + "_" + joint)
            for leg, joint in (name.split("_", 1) for name in names)
        ]
        self._joint_order = torch.tensor(order, device=parameter.device)
        self._joint_signs = parameter.new_tensor(
            [-1.0 if "_hip_" in name else 1.0 for name in names]
        )
        # A sagittal reflection flips polar y and axial x/z.
        self._body_signs = parameter.new_tensor([1, -1, -1, -1, 1, -1, 1, -1, 1])
        nominal = parameter.new_tensor(control.nominal_joint_pos_rad)
        if not torch.equal(self._reflect_joints(nominal), nominal):
            raise ValueError("Left-yaw supervision requires a reflected standing posture")

    def _reflect_joints(self, values: torch.Tensor) -> torch.Tensor:
        return values.index_select(-1, self._joint_order) * self._joint_signs

    @torch.no_grad()
    def targets(
        self, observations: torch.Tensor, commands: torch.Tensor, flat: torch.Tensor
    ) -> ActorSupervision:
        left_turn = (commands[..., :2] == 0).all(dim=-1) & (commands[..., 2] >= 0.30) & flat
        body, positions, velocities, previous_action = observations[left_turn].split(
            (9, ACTION_SIZE, ACTION_SIZE, ACTION_SIZE), dim=-1
        )
        reflected = torch.cat(
            (
                body * self._body_signs,
                self._reflect_joints(positions),
                self._reflect_joints(velocities),
                self._reflect_joints(previous_action),
            ),
            dim=-1,
        )
        actions = observations.new_zeros((*left_turn.shape, ACTION_SIZE))
        actions[left_turn] = self._reflect_joints(self.teacher(reflected))
        return ActorSupervision(actions, left_turn, self.weight)
