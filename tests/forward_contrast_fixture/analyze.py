"""Measure matched front-foot motion, input dependence and crossing results."""

import csv
import json
import sys
from pathlib import Path

from compare_pre_contact import compare

FRONT_FEET = ("FL", "FR")
SCENES = ("stairs-0", "stairs-1", "obstacles-0", "obstacles-1", "obstacles-longer")


def load(root, name):
    return json.loads((root / name).read_text())


def load_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def cutoff(metrics):
    contact = metrics["first_obstacle_contact"]
    return contact["sim_time_s"] if contact else metrics["survival_time_s"]


def foot_signal(root, scene, end_s):
    base = {
        round(float(row["sim_time_s"]), 8): row for row in load_csv(root / f"{scene}-velocity.csv")
    }
    result = {}
    for row in load_csv(root / f"{scene}-feet.csv"):
        foot = row["foot"]
        time = round(float(row["sim_time_s"]), 8)
        if foot not in FRONT_FEET or not 0.6 < time < round(end_s, 8):
            continue
        x, z = (float(row[f"center_{axis}_m"]) for axis in ("x", "z"))
        adjusted_x = x - float(base[time]["base_x_m"])
        adjusted_z = z - float(base[time]["base_z_m"])
        result[(foot, time)] = (x, z, adjusted_x, adjusted_z, row["contact"] == "True")
    return result


def paired_signal(directory_a, case_a, directory_b, case_b, end_s):
    first = foot_signal(directory_a, case_a, end_s)
    second = foot_signal(directory_b, case_b, end_s)
    times = sorted(first.keys() & second.keys())
    if not times:
        return None
    by_foot = {}
    for foot in FRONT_FEET:
        sample_times = [time for leg, time in times if leg == foot]
        a = [first[foot, time] for time in sample_times]
        b = [second[foot, time] for time in sample_times]
        if not a:
            continue
        changes = [
            tuple(1000 * (x - y) for x, y in zip(row_a[:4], row_b[:4], strict=True))
            for row_a, row_b in zip(a, b, strict=True)
        ]
        landings = []
        for samples in (a, b):
            landings.append(
                [
                    {"time_s": t, "x_m": s[0], "z_m": s[1], "base_relative_x_m": s[2]}
                    for prev, s, t in zip(samples[:-1], samples[1:], sample_times[1:], strict=True)
                    if not prev[4] and s[4]
                ]
            )
        by_foot[foot] = {
            "paired_samples": len(sample_times),
            "max_abs_world_dx_mm": max(abs(delta[0]) for delta in changes),
            "max_abs_world_dz_mm": max(abs(delta[1]) for delta in changes),
            "max_abs_base_relative_dx_mm": max(abs(delta[2]) for delta in changes),
            "max_abs_base_relative_dz_mm": max(abs(delta[3]) for delta in changes),
            "max_world_z_a_m": max(row[1] for row in a),
            "max_world_z_b_m": max(row[1] for row in b),
            "landings_a": landings[0],
            "landings_b": landings[1],
        }
    return by_foot


def main():
    root = Path(sys.argv[1])
    directories = {p.name: p for p in (root / "replay").iterdir() if p.is_dir()}
    report = {"replays": {}, "matched_sensors": {}}
    for label, folder in sorted(directories.items()):
        cases = {}
        for case in SCENES:
            metrics = load(folder, f"{case}.json")
            first_contact = metrics["first_obstacle_contact"]
            events = load(folder, f"{case}-side-events.json")
            clearance_s = metrics["obstacle_clearance"]["first_all_feet_clear_s"]
            comparable = first_contact and load(folder, "flat.json")["survival_time_s"] >= cutoff(
                metrics
            )
            if comparable:
                compare(
                    folder / f"{case}.json",
                    folder / f"{case}-velocity.csv",
                    folder / f"{case}-feet.csv",
                    folder / "flat-velocity.csv",
                    folder / "flat-feet.csv",
                    folder / f"{case}-paired.csv",
                )
            cases[case] = {
                "first_contact_s": first_contact["sim_time_s"] if first_contact else None,
                "survival_s": metrics["survival_time_s"],
                "fell": metrics["fell"],
                "route_completed": metrics["route_completed"],
                "clearance_s": clearance_s,
                "passed": metrics["route_completed"]
                and clearance_s is not None
                and not metrics["fell"],
                "side_contact_events": len(events),
                "front_foot_comparison_to_flat": (
                    paired_signal(folder, case, folder, "flat", cutoff(metrics))
                    if comparable
                    else None
                ),
            }
        report["replays"][label] = cases
    for label, folder in sorted(directories.items()):
        if not label.startswith("height-"):
            continue
        suffix = label.removeprefix("height-")
        comparisons = {}
        for peer in (f"proprio-{suffix}", f"masked-{suffix}"):
            if peer not in directories:
                continue
            comparisons[peer] = {
                scene: paired_signal(
                    folder,
                    scene,
                    directories[peer],
                    scene,
                    min(
                        cutoff(load(folder, f"{scene}.json")),
                        cutoff(load(directories[peer], f"{scene}.json")),
                    ),
                )
                for scene in SCENES
            }
        report["matched_sensors"][label] = comparisons
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
