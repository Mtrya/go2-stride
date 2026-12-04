"""Replay the same checkpoint after shifting only the second obstacle."""

import json
import sys
from pathlib import Path
from xml.etree import ElementTree

import torch

from go2_stride.mujoco.eval import main as evaluate
from go2_stride.mujoco.terrain import generate_terrain

SHIFTS_MM = (-60, -30, 0, 30, 60)


def replay(source, output, label, height_m, shift_mm):
    output.mkdir()
    scene = output / "scenario"
    scene_xml = generate_terrain(
        scene, "obstacles", "development", parameter_overrides={"obstacle_height_m": height_m}
    )
    xml = ElementTree.parse(scene_xml)
    second = xml.find("./worldbody/geom[@name='stride_obstacle_1']")
    assert second is not None
    x, y, z = map(float, second.attrib["pos"].split())
    if shift_mm:
        second.set("pos", f"{x + shift_mm / 1000} {y} {z}")
        xml.write(scene_xml, encoding="unicode")
    results = output / "metrics.json"
    args = [
        str(source),
        "--terrain-dir",
        str(scene),
        "--track-obstacle-contact",
        "--metrics-out",
        str(results),
        "--trajectory-out",
        str(output / "velocity.csv"),
        "--foot-trajectory-out",
        str(output / "feet.csv"),
    ]
    if evaluate(args) != 0:
        raise RuntimeError(f"Replay failed for {label}")
    record = json.loads(results.read_text())
    record["scene_path"] = "scenario/scene.xml"
    results.write_text(json.dumps(record, indent=2) + "\n")
    return {
        "shift_mm": shift_mm,
        "second_center_x_m": x + shift_mm / 1000,
        "first_contact": record["first_obstacle_contact"],
        "final_x_m": record["final_base_pos_m"][0],
        "clearance": record["obstacle_clearance"],
        "route_completed": record["route_completed"],
        "fell": record["fell"],
    }


def main(source, output):
    torch.set_num_threads(1)
    output.mkdir()
    cases = {"30mm-reference": (0.030, 0)}
    cases.update({f"55mm-{shift:+d}mm": (0.055, shift) for shift in SHIFTS_MM})
    summary = {}
    for label, (height, shift) in cases.items():
        summary[label] = replay(source, output / label, label, height, shift)
        print(f"GO2_OBSTACLE_SPACING {label} evaluated", flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
