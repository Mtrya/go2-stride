"""Compare three fixed MuJoCo acceptance reports and align pre-contact feet."""

import argparse
import csv
import json
from pathlib import Path

from compare_pre_contact import compare


def load_report(directory):
    return json.loads((directory / "summary.json").read_text(encoding="utf-8"))


def trace_ends_before(path, time_s):
    with path.open(encoding="utf-8", newline="") as stream:
        return not any(float(row["sim_time_s"]) >= time_s - 1e-9 for row in csv.DictReader(stream))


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
    if any(trace_ends_before(path, contact["sim_time_s"]) for path in (real_trace, control_trace)):
        return {"unavailable": "rollout_ended_before_contact", "first_obstacle_contact": contact}
    prefix = output / f"{case}-real-vs-{arm}"
    metrics = prefix.with_suffix(".json")
    aligned = prefix.with_suffix(".csv")
    metrics.write_text(json.dumps({"first_obstacle_contact": contact}) + "\n")
    detail = compare(
        metrics,
        real_trace,
        real / case / "feet.csv",
        control_trace,
        control / case / "feet.csv",
        aligned,
        body_relative=True,
    )
    with aligned.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["foot"] in ("FL", "FR")]
    detail["output"] = aligned.name
    detail["max_abs_front_foot_delta_m"] = {
        axis: max((abs(float(row[f"delta_{axis}_m"])) for row in rows), default=None)
        for axis in "xz"
    }
    return detail


def compare_reports(real, masked, proprio, output):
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
        pre_contact = {}
        if case in ("stairs", "obstacles"):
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
    args = parser.parse_args()
    try:
        summary = compare_reports(**vars(args))
    except (OSError, ValueError, KeyError, csv.Error) as error:
        parser.error(str(error))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
