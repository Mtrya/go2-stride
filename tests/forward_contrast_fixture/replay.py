"""Replay matched front-height policies and measure contact geometry without changing physics."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from go2_stride.mujoco import eval as evaluator
from go2_stride.mujoco.control import MuJoCoPolicy
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.mujoco.terrain import generate_terrain

FEET = ("FL", "FR", "RL", "RR")
SCENES = ("flat", "stairs-0", "stairs-1", "obstacles-0", "obstacles-1", "obstacles-longer")


class PlaneHeight:
    """Measure the body height above a flat plane from the same physical state."""

    def __init__(self, count):
        self.count = count

    def measure(self, state):
        return np.full(self.count, state.base_pos_m[2])


class PlaneHeightPolicy(MuJoCoPolicy):
    def __init__(self, sim, policy, control):
        super().__init__(sim, policy, control)
        self._height_sensor = PlaneHeight(len(policy.config.forward_height_probes_m))


class SideContactObserver(Go2MuJoCoSim):
    """Record the start of each foot/block flank contact on a separate MuJoCo state."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.probe = mujoco.MjData(self.model)
        self.foot_ids = {self.model.geom(foot).id: foot for foot in FEET}
        self.course_ids = {
            geom_id: self.model.geom(geom_id).name
            for geom_id in range(self.model.ngeom)
            if self.model.geom(geom_id).name.startswith(("stride_step_", "stride_obstacle_"))
        }
        self.previous_contacts = set()
        self.events = []

    def step_joint_targets(self, joint_targets_rad, n_substeps=1, **kwargs):
        for _ in range(n_substeps):
            state = super().step_joint_targets(joint_targets_rad, n_substeps=1, **kwargs)
            self.probe.qpos[:] = self.data.qpos
            self.probe.mocap_pos[:] = self.data.mocap_pos
            self.probe.mocap_quat[:] = self.data.mocap_quat
            self.probe.eq_active[:] = self.data.eq_active
            mujoco.mj_fwdPosition(self.model, self.probe)
            current = set()
            for contact in self.probe.contact:
                if contact.dist > 0 or abs(contact.frame[2]) >= 0.5:
                    continue
                first, second = map(int, contact.geom)
                if second in self.foot_ids:
                    first, second = second, first
                if first in self.foot_ids and second in self.course_ids:
                    current.add((self.foot_ids[first], self.course_ids[second]))
            self.events.extend(
                {"time_s": state.sim_time_s, "foot": foot, "terrain": terrain}
                for foot, terrain in sorted(current - self.previous_contacts)
            )
            self.previous_contacts = current
        return state


def replay(root, case, checkpoint, out, mask=False):
    scene = root / "generated" / case
    info_file = root / "scenes" / f"{case}.json"
    if not (scene / "scene.xml").exists():
        info = json.loads(info_file.read_text()) if info_file.exists() else {"terrain": "flat"}
        generate_terrain(
            scene,
            info["terrain"],
            info.get("split", "development"),
            seed=info.get("seed"),
            parameter_overrides=info.get("parameters"),
        )
    out.mkdir(parents=True, exist_ok=True)
    base = out / f"{case}-velocity.csv"
    feet = out / f"{case}-feet.csv"
    metrics = out / f"{case}.json"
    args = [
        str(checkpoint),
        "--terrain-dir",
        str(scene),
        "--schedule",
        str(root / "scenes/cross.json"),
        "--metrics-out",
        str(metrics),
        "--trajectory-out",
        str(base),
        "--foot-trajectory-out",
        str(feet),
        "--track-obstacle-contact",
    ]
    sims = []

    def observed_sim(*args, **kwargs):
        sim = SideContactObserver(*args, **kwargs)
        sims.append(sim)
        return sim

    if mask:
        with patch.object(evaluator, "MuJoCoPolicy", PlaneHeightPolicy):
            assert evaluator.main(args) == 0
    else:
        assert evaluator.main(args) == 0
    reference = [p.read_bytes() for p in (base, feet, metrics)]
    if case != "flat":
        klass = PlaneHeightPolicy if mask else MuJoCoPolicy
        with (
            patch.object(evaluator, "Go2MuJoCoSim", observed_sim),
            patch.object(evaluator, "MuJoCoPolicy", klass),
        ):
            assert evaluator.main(args) == 0
        assert [p.read_bytes() for p in (base, feet, metrics)] == reference
    side_events = sims[-1].events if sims else []
    (out / f"{case}-side-events.json").write_text(json.dumps(side_events, indent=2) + "\n")


def main():
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    for arg in sys.argv[2:]:
        label, filename = arg.split("=", 1)
        mask = label.startswith("masked-")
        for case in SCENES:
            replay(root, case, Path(filename), root / "replay" / label, mask=mask)


if __name__ == "__main__":
    main()
