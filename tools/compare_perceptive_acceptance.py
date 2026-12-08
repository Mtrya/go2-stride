"""Compare three fixed MuJoCo acceptance reports and align pre-contact feet."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from itertools import chain, islice, repeat
from math import isfinite
from pathlib import Path

from compare_pre_contact import COMMAND, FEET, POSITION, _rows, _same_time, compare

FRONT_FEET = ("FL", "FR")


def load_report(directory):
    return json.loads((directory / "summary.json").read_text(encoding="utf-8"))


def verify_rollout_traces(directory, rollout, schedule, period_s):
    from go2_stride.mujoco.control import step_count

    counts = [step_count(segment.duration_s, period_s) for segment in schedule]
    if rollout["total_steps"] != sum(counts):
        raise ValueError(f"{directory}: total steps differ from the fixed schedule")
    completed = rollout["completed_steps"]
    if type(completed) is not int or not 0 <= completed <= rollout["total_steps"]:
        raise ValueError(f"{directory}: invalid completed step count")
    velocity = list(_rows(directory / "velocity.csv", ("sim_time_s", *COMMAND)))
    body = list(_rows(directory / "body.csv", ("sim_time_s",)))
    feet = list(_rows(directory / "feet.csv", ("sim_time_s", "foot")))
    if len(velocity) != completed or len(body) != completed or len(feet) != completed * len(FEET):
        raise ValueError(f"{directory}: trace sample counts differ from the rollout")
    commands = chain.from_iterable(
        repeat(segment, count) for segment, count in zip(schedule, counts, strict=True)
    )
    for index, (sample, motion, segment) in enumerate(
        zip(velocity, body, islice(commands, completed), strict=True)
    ):
        time = float(sample["sim_time_s"])
        contacts = feet[index * len(FEET) : (index + 1) * len(FEET)]
        if (
            not _same_time(time, (index + 1) * period_s)
            or not _same_time(float(motion["sim_time_s"]), time)
            or {row["foot"] for row in contacts} != set(FEET)
            or not all(_same_time(float(row["sim_time_s"]), time) for row in contacts)
        ):
            raise ValueError(f"{directory}: misaligned trace sample at control step {index + 1}")
        if tuple(float(sample[axis]) for axis in COMMAND) != (
            segment.vx_m_s,
            segment.vy_m_s,
            segment.wz_rad_s,
        ):
            raise ValueError(f"{directory}: velocity command differs at control step {index + 1}")
        if segment.target_base_height_m is not None:
            height = sample.get("cmd_base_height_m")
            if height in (None, "") or float(height) != segment.target_base_height_m:
                raise ValueError(f"{directory}: height command differs at control step {index + 1}")


def verify_full_suite(report, arm, directory):
    from eval_acceptance import SPLITS, case_schedule, cases

    from go2_stride.assets import MUJOCO_MENAGERIE_COMMIT
    from go2_stride.mujoco.terrain import TERRAIN_SETS, route_half_width_m, terrain_course

    split = report["split"]
    if split not in SPLITS:
        raise ValueError(f"{arm}: unsupported acceptance split {split!r}")
    expected = cases(split)
    results = report["results"]
    if results.keys() != expected.keys():
        missing = sorted(expected.keys() - results.keys())
        unexpected = sorted(results.keys() - expected.keys())
        raise ValueError(f"{arm}: incomplete suite, missing {missing}, unexpected {unexpected}")
    terrain_split = SPLITS[split]
    defaults, seed = TERRAIN_SETS[terrain_split]
    # Legacy reports contain no explicit control period. The fixed suite used 50 Hz.
    period_s = report.get("control_period_s", 0.02)
    if not isfinite(period_s) or period_s <= 0:
        raise ValueError(f"{arm}: invalid control period")
    passed = total = 0
    for name, case in expected.items():
        item = results[name]
        if item["rollout"] is None:
            raise ValueError(f"{arm}/{name}: case was not executed")
        protocol = {"descending": False, **item["protocol"]}
        if protocol != json.loads(json.dumps(asdict(case))):
            raise ValueError(f"{arm}/{name}: does not use the fixed protocol")
        parameters = replace(defaults, **(case.scene_overrides or {}))
        _, goal = terrain_course(case.terrain, parameters, seed)
        scenario = {
            "terrain": case.terrain,
            "split": terrain_split,
            "seed": seed,
            "parameters": asdict(parameters),
            "menagerie_commit": MUJOCO_MENAGERIE_COMMIT,
            "route_goal_x_m": goal,
            "route_half_width_m": route_half_width_m(case.terrain, parameters),
        }
        if item["scenario"] != scenario:
            raise ValueError(f"{arm}/{name}: does not use the fixed scene")
        if item["passed"] != (not item["reasons"]):
            raise ValueError(f"{arm}/{name}: inconsistent verdict")
        verify_rollout_traces(directory / name, item["rollout"], case_schedule(case), period_s)
        if not case.extreme and not case.supplementary:
            total += 1
            passed += item["passed"]
    if report["acceptance"] != {"passed": passed, "total": total}:
        raise ValueError(f"{arm}: inconsistent acceptance totals")


def trace_ends_before(path, time_s):
    with path.open(encoding="utf-8", newline="") as stream:
        return not any(float(row["sim_time_s"]) >= time_s - 1e-9 for row in csv.DictReader(stream))


def clearance_in_lane(path, scenario, clearance):
    """Check the first all-foot clearance against the first base lane exit."""
    if clearance is None:
        return None
    clear_s = clearance["first_all_feet_clear_s"]
    width = float(scenario["route_half_width_m"])
    if not isfinite(width) or width <= 0:
        raise ValueError(f"{path}: invalid route half-width")
    exit_s = None
    clear_sample_exists = False
    last_time = 0.0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            time = float(row["sim_time_s"])
            y = float(row["base_y_m"])
            if not isfinite(time) or time <= last_time or not isfinite(y):
                raise ValueError(f"{path}: invalid trajectory timestamp or lateral position")
            if exit_s is None and abs(y) > width:
                exit_s = time
            if clear_s is not None and abs(time - clear_s) <= 1e-9:
                clear_sample_exists = True
            last_time = time
    if clear_s is not None and not clear_sample_exists:
        raise ValueError(f"{path}: missing trajectory frame at first all-foot clearance")
    return {
        "first_lane_exit_s": exit_s,
        "all_feet_clear_in_lane": clear_s is not None
        and (exit_s is None or clear_s < exit_s - 1e-9),
    }


def front_foot_metrics(path, frames):
    peaks = {foot: None for foot in FRONT_FEET}
    landings = dict.fromkeys(FRONT_FEET)
    previous_contact = dict.fromkeys(FRONT_FEET)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in islice(csv.DictReader(stream), frames * len(FEET)):
            foot = row["foot"]
            if foot not in peaks:
                continue
            height = float(row["center_z_m"])
            peaks[foot] = height if peaks[foot] is None else max(height, peaks[foot])
            touching = row.get("contact")
            if previous_contact[foot] == "False" and touching == "True" and landings[foot] is None:
                landings[foot] = {name: float(row[name]) for name in ("sim_time_s", *POSITION)}
            previous_contact[foot] = touching
    return {
        foot: {"peak_center_z_m": peaks[foot], "first_support_landing": landings[foot]}
        for foot in FRONT_FEET
    }


def compare_feet(case, arm, real, control, entries, output):
    if not entries["real"]["rollout"] or not entries[arm]["rollout"]:
        return {"unavailable": "rollout_not_executed"}
    events = [
        entries[name]["first_obstacle_contact"]
        for name in ("real", arm)
        if entries[name]["first_obstacle_contact"] is not None
    ]
    if not events:
        return {"unavailable": "no_obstacle_contact"}
    contact = min(events, key=lambda event: event["sim_time_s"])
    real_trace = real / case / "velocity.csv"
    control_trace = control / case / "velocity.csv"
    real_feet = real / case / "feet.csv"
    control_feet = control / case / "feet.csv"
    if any(trace_ends_before(path, contact["sim_time_s"]) for path in (real_trace, control_trace)):
        return {"unavailable": "rollout_ended_before_contact", "first_obstacle_contact": contact}
    prefix = output / f"{case}-real-vs-{arm}"
    metrics = prefix.with_suffix(".json")
    aligned = prefix.with_suffix(".csv")
    metrics.write_text(json.dumps({"first_obstacle_contact": contact}) + "\n")
    detail = compare(
        metrics,
        real_trace,
        real_feet,
        control_trace,
        control_feet,
        aligned,
        body_relative=True,
    )
    with aligned.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["foot"] in FRONT_FEET]
    detail["output"] = aligned.name
    detail["max_abs_front_foot_delta_m"] = {
        axis: max((abs(float(row[f"delta_{axis}_m"])) for row in rows), default=None)
        for axis in "xz"
    }
    frames = detail["pre_contact_control_steps"]
    detail["front_feet_world"] = {
        "real": front_foot_metrics(real_feet, frames),
        arm: front_foot_metrics(control_feet, frames),
    }
    return detail


def compare_reports(real, masked, proprio, output, require_full_suite=False):
    directories = {"real": real, "masked": masked, "proprio": proprio}
    reports = {arm: load_report(path) for arm, path in directories.items()}
    reference = reports["real"]
    split = reference["split"]
    if any(report["split"] != split for report in reports.values()):
        raise ValueError("The three reports must use the same split")
    hashes = {arm: report["checkpoint_sha256"] for arm, report in reports.items()}
    if hashes["real"] != hashes["masked"] or hashes["real"] == hashes["proprio"]:
        raise ValueError(
            "Use one shared forward checkpoint and a separate proprioceptive checkpoint"
        )
    modes = {arm: report["forward_height"] for arm, report in reports.items()}
    if modes != {"real": "actual", "masked": "flat", "proprio": "actual"}:
        raise ValueError("Only the masked report may use --flat-forward-height")
    if require_full_suite:
        for arm, report in reports.items():
            verify_full_suite(report, arm, directories[arm])

    results = {arm: report["results"] for arm, report in reports.items()}
    if any(cases.keys() != results["real"].keys() for cases in results.values()):
        raise ValueError("The three reports must contain the same cases")
    for case in results["real"]:
        executed = [report[case] for report in results.values() if report[case]["rollout"]]
        if executed:
            source = executed[0]
            if any(
                (item["protocol"], item["scenario"]) != (source["protocol"], source["scenario"])
                for item in executed[1:]
            ):
                raise ValueError(f"{case}: mismatched protocol or scene")

    output.mkdir(parents=True)
    comparisons = {}
    for case in results["real"]:
        entries = {arm: results[arm][case] for arm in reports}
        verdicts = {
            arm: {
                "passed": result["passed"],
                "reasons": result["reasons"],
                "in_lane_finish": result.get("route_completed"),
                "clearance": result.get("clearance"),
                "first_obstacle_contact": result.get("first_obstacle_contact"),
            }
            for arm, result in entries.items()
        }
        for arm, result in entries.items():
            rollout = result["rollout"]
            if rollout is not None:
                verdicts[arm]["fell"] = rollout["fell"]
                if "first_fall" in rollout:
                    verdicts[arm]["first_fall"] = rollout["first_fall"]
        pre_contact = {}
        if case in ("stairs", "obstacles"):
            for arm, result in entries.items():
                verdicts[arm]["clearance_order"] = clearance_in_lane(
                    directories[arm] / case / "velocity.csv",
                    result.get("scenario"),
                    result.get("clearance"),
                )
        if case in ("stairs", "obstacles", "rough", "rubble"):
            for arm in ("masked", "proprio"):
                pre_contact[arm] = compare_feet(case, arm, real, directories[arm], entries, output)
        comparisons[case] = {"verdicts": verdicts, "pre_contact": pre_contact}

    return {
        "split": split,
        "checkpoint_sha256": hashes,
        "acceptance": {arm: report["acceptance"] for arm, report in reports.items()},
        "cases": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("real", "masked", "proprio", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--require-full-suite",
        action="store_true",
        help="Require all fixed acceptance cases to have run and verify their protocol and scene",
    )
    args = parser.parse_args()
    try:
        summary = compare_reports(**vars(args))
    except (OSError, ValueError, KeyError, csv.Error) as error:
        parser.error(str(error))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
