"""Sagittal reflection for Go2 commands, joint actions and observations."""

import torch

from go2_stride.interface import ACTION_SIZE, OBSERVATION_SIZE, ControlConfig


class Go2SagittalReflection:
    def __init__(
        self,
        control: ControlConfig,
        tensor: torch.Tensor,
        critic_probes: tuple[tuple[float, float], ...] = (),
        *,
        actor_probes: tuple[tuple[float, float], ...] = (),
    ) -> None:
        opposite = {"FL": "FR", "FR": "FL", "RL": "RR", "RR": "RL"}
        names = control.joint_names
        order = [
            names.index(f"{opposite[leg]}_{joint}")
            for leg, joint in (name.split("_", 1) for name in names)
        ]
        self._joint_order = torch.tensor(order, device=tensor.device)
        self._joint_signs = tensor.new_tensor([-1 if "_hip_" in name else 1 for name in names])
        # Command y/yaw, axial angular x/z, then polar gravity y.
        self._body_signs = tensor.new_tensor([1, -1, -1, -1, 1, -1, 1, -1, 1])
        self._linear_signs = tensor.new_tensor([1, -1, 1])
        self._height_command_size = control.proprioceptive_size - OBSERVATION_SIZE
        self._actor_probe_order = self._mirror_probes(actor_probes, tensor.device)
        self._critic_probe_order = self._mirror_probes(critic_probes, tensor.device)
        self.actor_size = control.proprioceptive_size + len(actor_probes)
        self.critic_size = self.actor_size + 3 + len(critic_probes)
        nominal = tensor.new_tensor(control.nominal_joint_pos_rad)
        if not torch.equal(self.joints(nominal), nominal):
            raise ValueError("Go2 reflection requires a symmetric nominal posture")

    @staticmethod
    def _mirror_probes(probes: tuple[tuple[float, float], ...], device) -> torch.Tensor:
        try:
            order = [probes.index((x, -y)) for x, y in probes]
        except ValueError as error:
            raise ValueError("Sagittal augmentation requires left/right pairs of probes") from error
        return torch.tensor(order, dtype=torch.long, device=device)

    def joints(self, values: torch.Tensor) -> torch.Tensor:
        return values.index_select(-1, self._joint_order) * self._joint_signs

    def actor(self, observations: torch.Tensor) -> torch.Tensor:
        body, positions, velocities, previous_action, target_height, heights = observations.split(
            (
                9,
                ACTION_SIZE,
                ACTION_SIZE,
                ACTION_SIZE,
                self._height_command_size,
                len(self._actor_probe_order),
            ),
            dim=-1,
        )
        return torch.cat(
            (
                body * self._body_signs,
                self.joints(positions),
                self.joints(velocities),
                self.joints(previous_action),
                target_height,
                heights.index_select(-1, self._actor_probe_order),
            ),
            dim=-1,
        )

    def critic(self, observations: torch.Tensor) -> torch.Tensor:
        actor, linear, heights = observations.split(
            (self.actor_size, 3, len(self._critic_probe_order)), dim=-1
        )
        return torch.cat(
            (
                self.actor(actor),
                linear * self._linear_signs,
                heights.index_select(-1, self._critic_probe_order),
            ),
            dim=-1,
        )
