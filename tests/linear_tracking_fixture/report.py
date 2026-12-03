"""Summarize the matched initialization comparison from recorded replays."""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary = {}
for metrics_path in sorted((root / "mujoco").glob("*/metrics.json")):
    label = metrics_path.parent.name
    measured = json.loads(metrics_path.read_text())
    summary[label] = {
        "paired_order_pass": all(
            measured[name]["passed"] for name in ("forward-first", "reverse-first")
        ),
        "direct_reversal_pass": measured["direct-reversal"]["passed"],
        "scenarios": {},
    }
    for scenario, record in measured.items():
        segments = [segment for segment in record["segments"] if segment["evaluated"]]
        summary[label]["scenarios"][scenario] = {
            "survived_s": record["summary"]["survival_time_s"],
            "fell": record["summary"]["fell"],
            "segments": [
                {
                    "target": segment["target_vx_m_s"],
                    "metrics": segment["metrics"],
                    "pass": segment["passed"],
                }
                for segment in segments
            ],
        }
(root / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
for label, record in summary.items():
    print(label, "paired", record["paired_order_pass"], "direct", record["direct_reversal_pass"])
    for scenario, result in record["scenarios"].items():
        parts = []
        for segment in result["segments"]:
            target = segment["target"]
            metrics = segment["metrics"]
            if metrics is None:
                parts.append(f"{target:+.1f}: incomplete")
                continue
            metric_name = "vx_median_m_s" if target else "xy_speed_median_m_s"
            parts.append(
                f"{target:+.1f}: {metrics[metric_name]:+.3f}{'*' if segment['pass'] else ''}"
            )
        print(" ", scenario, "; ".join(parts), "fell" if result["fell"] else "")
