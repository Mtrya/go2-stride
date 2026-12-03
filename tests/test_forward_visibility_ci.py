"""Measure terrain availability on the published history policy's approach."""

import base64
import csv
import json
import tarfile
import tomllib
from dataclasses import asdict
from pathlib import Path

import numpy as np

from go2_stride.mujoco import eval as evaluator
from go2_stride.mujoco.control import MuJoCoPolicy
from go2_stride.mujoco.height_sensor import MuJoCoHeightSensor
from go2_stride.mujoco.terrain import generate_terrain

FIXTURE = Path(__file__).with_name("forward_visibility_fixture")
CONFIG = Path("configs/rough-terrain-forward-height.toml")
CASES = ("flat", "stairs-0", "stairs-1", "obstacles-0", "obstacles-1")


def test_visibility_on_matched_approaches(tmp_path, monkeypatch, capsys):
    output = tmp_path / "forward-probe-visibility"
    output.mkdir()
    offsets = tuple(
        map(tuple, tomllib.loads(CONFIG.read_text())["policy"]["forward_height_probes_m"])
    )
    results = {}
    for case in CASES:
        info = json.loads((FIXTURE / f"{case}.json").read_text()) if case != "flat" else {}
        scene = generate_terrain(
            tmp_path / case,
            info.get("terrain", "flat"),
            info.get("split", "development"),
            seed=info.get("seed"),
            parameter_overrides=info.get("parameters"),
        )
        scan_rows = []

        class ProbeObserver(MuJoCoPolicy):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.observer = MuJoCoHeightSensor(self.sim, offsets)

            def step(self, requested_command):
                state = self.telemetry
                surface_z_m = state.base_pos_m[2] - self.observer.measure(state)
                scan_rows.append((state.sim_time_s, *surface_z_m))
                return super().step(requested_command)

        options = dict(
            checkpoint_path=FIXTURE / "policy-0100.pt",
            schedule=tuple(
                evaluator.CommandSegment(**row)
                for row in json.loads((FIXTURE / "cross.json").read_text())
            ),
            scene_path=scene,
        )
        feet, contacts = [], []
        reference, reference_samples = evaluator.evaluate_checkpoint_in_mujoco(
            **options, foot_samples=[], obstacle_contacts=[]
        )
        with monkeypatch.context() as patch:
            patch.setattr(evaluator, "MuJoCoPolicy", ProbeObserver)
            summary, trajectory = evaluator.evaluate_checkpoint_in_mujoco(
                **options, foot_samples=feet, obstacle_contacts=contacts
            )
        assert summary == reference and trajectory == reference_samples
        assert len(scan_rows) == len(trajectory)
        with (output / f"{case}-scan.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ("input_time_s", *(f"x{x:.2f}_y{y:.2f}_ground_z_m" for x, y in offsets))
            )
            writer.writerows(scan_rows)
        with (output / f"{case}-feet.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(asdict(feet[0])))
            writer.writeheader()
            writer.writerows(map(asdict, feet))
        evaluator.save_trajectory_csv(output / f"{case}-base.csv", trajectory)
        heights = np.asarray(scan_rows)
        first_contact_s = contacts[0].sim_time_s if contacts else None
        before = heights if first_contact_s is None else heights[heights[:, 0] < first_contact_s]
        seen = before[np.any(before[:, 1:] > 1e-6, axis=1)]
        results[case] = {
            "first_contact_s": first_contact_s,
            "first_seen_s": float(seen[0, 0]) if len(seen) else None,
            "seen_pre_contact_ticks": len(seen),
            "pre_contact_ticks": len(before),
            "max_simultaneous_nonflat_probes": int(
                np.count_nonzero(before[:, 1:] > 1e-6, axis=1).max()
            ),
            "pre_contact_max_z_m": float(before[:, 1:].max()),
        }
    (output / "summary.json").write_text(json.dumps(results, indent=2))
    shutil_source = output / Path(__file__).name
    shutil_source.write_bytes(Path(__file__).read_bytes())
    archive = tmp_path / "forward-probe-visibility.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=6) as stream:
        stream.add(output, arcname=output.name)
    payload = base64.b64encode(archive.read_bytes()).decode()
    with capsys.disabled():
        for offset in range(0, len(payload), 8192):
            print(f"GO2_HISTORY_CHUNK {offset} {payload[offset : offset + 8192]}")
        print(f"GO2_HISTORY_COMPLETE {len(payload)}")
