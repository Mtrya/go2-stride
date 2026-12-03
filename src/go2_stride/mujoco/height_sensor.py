"""Vertical terrain queries for a forward-height observation in MuJoCo."""

import mujoco
import numpy as np
import torch

from go2_stride.mujoco.sim import Go2MuJoCoSim, StepTelemetry
from go2_stride.perception import heading_probe_positions_xy


class MuJoCoHeightSensor:
    def __init__(
        self, sim: Go2MuJoCoSim, forward_height_probes_m: tuple[tuple[float, float], ...]
    ) -> None:
        self._sim = sim
        self._offsets = torch.as_tensor(forward_height_probes_m, dtype=torch.float64)
        model = sim.model
        static = model.body_weldid[model.geom_bodyid] == 0
        collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        terrain = static & collidable
        groups = np.unique(model.geom_group[terrain])
        if not groups.size or np.isin(model.geom_group[~terrain], groups).any():
            raise ValueError("Forward height rays require separate terrain collision geom groups")
        self._mask = np.zeros(mujoco.mjNGROUP, dtype=np.uint8)
        self._mask[groups] = 1
        self._down = np.array((0.0, 0.0, -1.0))

    def measure(self, state: StepTelemetry) -> np.ndarray:
        xy = heading_probe_positions_xy(
            torch.as_tensor(state.base_pos_m, dtype=self._offsets.dtype),
            torch.as_tensor(state.base_quat_wxyz, dtype=self._offsets.dtype),
            self._offsets,
        ).numpy()
        lift_m = 1.0
        height = state.base_pos_m[2] + lift_m
        distances = np.fromiter(
            (
                mujoco.mj_ray(
                    self._sim.model,
                    self._sim.data,
                    np.array((x, y, height)),
                    self._down,
                    self._mask,
                    True,
                    -1,
                    None,
                )
                for x, y in xy
            ),
            dtype=np.float64,
            count=len(xy),
        )
        if (distances < 0).any():
            raise FloatingPointError("A forward height ray did not hit the terrain")
        return distances - lift_m
