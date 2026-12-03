"""Independently record right-rear foot contacts at each physics step."""

import base64
import csv
import json
import tarfile
from pathlib import Path

import mujoco

from go2_stride.mujoco import eval as evaluator
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.mujoco.terrain import generate_terrain

FIXTURE = Path(__file__).with_name("stair_terminal_fixture")


class RightRearProbe(Go2MuJoCoSim):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.probe = mujoco.MjData(self.model)
        self.foot_id = self.model.geom("RR").id
        self.rows = []

    def step_joint_targets(self, joint_targets_rad, n_substeps=1, **gains):
        for _ in range(n_substeps):
            telemetry = super().step_joint_targets(joint_targets_rad, n_substeps=1, **gains)
            self.probe.qpos[:] = self.data.qpos
            self.probe.mocap_pos[:] = self.data.mocap_pos
            self.probe.mocap_quat[:] = self.data.mocap_quat
            self.probe.eq_active[:] = self.data.eq_active
            mujoco.mj_fwdPosition(self.model, self.probe)
            contacts = {}
            for contact in self.probe.contact:
                a, b = map(int, contact.geom)
                if contact.dist > 0 or min(a, b) < 0 or self.foot_id not in (a, b):
                    continue
                other = a if b == self.foot_id else b
                if self.model.geom_bodyid[other] != 0:
                    continue
                name = self.model.geom(other).name or f"geom_{other}"
                if name not in contacts or contact.dist < contacts[name]["separation_m"]:
                    contacts[name] = {
                        "separation_m": float(contact.dist),
                        "position_m": contact.pos.tolist(),
                    }
            time_s = telemetry.sim_time_s
            self.rows.append(
                (
                    time_s,
                    *self.probe.geom_xpos[self.foot_id],
                    json.dumps(contacts, separators=(",", ":")),
                )
            )
        return telemetry


def test_replay_stair_last_tread_contacts(tmp_path, monkeypatch, capsys):
    out = tmp_path / "right-rear-last-tread"
    out.mkdir()
    metadata = json.loads((FIXTURE / "stairs-1.json").read_text())
    generate_terrain(
        tmp_path / "stairs",
        "stairs",
        metadata["split"],
        seed=metadata["seed"],
        parameter_overrides=metadata["parameters"],
    )
    simulators = []

    def tracked_sim(*args, **kwargs):
        sim = RightRearProbe(*args, **kwargs)
        simulators.append(sim)
        return sim

    for name, route in (("balanced", False), ("pause", True)):
        metrics = out / f"{name}.json"
        arguments = [
            str(FIXTURE / f"{name}-0150.pt"),
            "--terrain-dir",
            str(tmp_path / "stairs"),
            "--schedule",
            str(FIXTURE / "cross.json"),
            "--track-obstacle-contact",
        ]
        files = (metrics, out / f"{name}-velocity.csv", out / f"{name}-feet.csv")
        outputs = [
            option
            for path, label in zip(files, ("metrics", "trajectory", "foot-trajectory"))
            for option in (f"--{label}-out", str(path))
        ]
        assert evaluator.main(arguments + outputs) == 0
        reference = [path.read_bytes() for path in files]
        with monkeypatch.context() as patch:
            patch.setattr(evaluator, "Go2MuJoCoSim", tracked_sim)
            assert evaluator.main(arguments + outputs) == 0
        assert [path.read_bytes() for path in files] == reference
        sim = simulators[-1]
        measure = json.loads(metrics.read_text())
        assert measure["route_completed"] is route and not measure["fell"]
        assert len(sim.rows) == 4000
        with (out / f"{name}-physics.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("time_s", "rr_x_m", "rr_y_m", "rr_z_m", "world_contacts"))
            writer.writerows(sim.rows)
    (out / "runtime.json").write_text(
        json.dumps({"mujoco": mujoco.__version__, "physics_dt_s": simulators[-1].dt_s})
    )
    (out / "test_final_tread_contact_ci.py").write_bytes(Path(__file__).read_bytes())
    archive = tmp_path / "right-rear-last-tread.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=6) as stream:
        stream.add(out, arcname=out.name)
    payload = base64.b64encode(archive.read_bytes()).decode()
    with capsys.disabled():
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
