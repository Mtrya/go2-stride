"""Summarize cumulative Genesis obstacle events at the highest curriculum tier."""

import argparse
import json
from pathlib import Path


def summarize(log, every):
    last = None
    reports = []
    for line in log:
        row = json.loads(line)
        last = row
        if row["iteration"] % every == 0:
            reports.append(report(row))
    if last is None:
        raise ValueError("Expected at least one completed PPO update")
    if last["iteration"] % every:
        reports.append(report(last))
    return reports


def report(row):
    counts = row["terrain"]["obstacle_speed"]
    by_speed = []
    for speed, wins, failures, exits in zip(
        counts["speeds_m_s"],
        counts["crossings"],
        counts["failures"],
        counts["lane_exits"],
        strict=True,
    ):
        wins, failures, exits = wins[-1], failures[-1], exits[-1]
        if not 0 <= exits <= failures or wins < 0:
            raise ValueError(f"Invalid highest-tier counters for {speed:g} m/s")
        ended = wins + failures
        by_speed.append(
            {
                "speed_m_s": speed,
                "ended": ended,
                "crossings": wins,
                "lane_exits": exits,
                "crossing_fraction": wins / ended if ended else None,
                "lane_exit_fraction": exits / ended if ended else None,
            }
        )
    return {"iteration": row["iteration"], "transitions": row["transitions"], "speeds": by_speed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_logs", type=Path, nargs="+")
    parser.add_argument("--every", type=int, default=50)
    args = parser.parse_args()
    if args.every < 1:
        parser.error("--every must be positive")
    reports = {}
    for path in args.training_logs:
        with path.open(encoding="utf-8") as log:
            reports[str(path)] = summarize(log, args.every)
    print(json.dumps(reports, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
