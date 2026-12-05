"""Build frozen reflected action targets for left turns in a Go2 PPO rollout."""

from copy import deepcopy

import torch

from go2_stride.interface import ACTION_SIZE, OBSERVATION_SIZE, ControlConfig
from go2_stride.rl.policy import ActorCritic
from go2_stride.rl.ppo import ActorSupervision
from go2_stride.rl.symmetry import Go2SagittalReflection


class LeftYawSupervision:
    def __init__(self, source: ActorCritic, control: ControlConfig, weight: float) -> None:
        if (
            source.config.actor_history != "none"
            or source.config.actor_obs_size != OBSERVATION_SIZE
        ):
            raise ValueError("Left-yaw supervision requires a single Go2 proprioceptive frame")
        self.teacher = deepcopy(source).eval().requires_grad_(False)
        self.weight = weight
        self.reflection = Go2SagittalReflection(control, next(source.parameters()))

    @torch.no_grad()
    def targets(
        self, observations: torch.Tensor, commands: torch.Tensor, flat: torch.Tensor
    ) -> ActorSupervision:
        left_turn = (commands[..., :2] == 0).all(dim=-1) & (commands[..., 2] >= 0.30) & flat
        reflected = self.reflection.actor(observations[left_turn])
        actions = observations.new_zeros((*left_turn.shape, ACTION_SIZE))
        actions[left_turn] = self.reflection.joints(self.teacher(reflected))
        return ActorSupervision(actions, left_turn, self.weight)
