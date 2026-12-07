"""Identify and summarize contacts between foot spheres and obstacle tops."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from math import hypot, sqrt


@dataclass(frozen=True)
class TopContact:
    tick: int
    foot: str
    obstacle: str
    foot_x_m: float
    foot_y_m: float


def sample_top_contacts(
    data, feet: dict[int, str], boxes: dict[int, str], tick: int
) -> Iterator[TopContact]:
    """Return one touching sample per foot and upward-facing obstacle surface."""
    seen = set()
    for contact in data.contact:
        if contact.dist > 0:
            continue
        first, second = map(int, contact.geom)
        if first in boxes and second in feet:
            box, foot, sign = first, second, 1
        elif second in boxes and first in feet:
            box, foot, sign = second, first, -1
        else:
            continue
        pair = (foot, box)
        # MuJoCo orders the normal from geom 0 to geom 1. Generated boxes
        # have horizontal top faces. Require a near-vertical upward normal.
        if sign * contact.frame[2] < 0.9 or pair in seen:
            continue
        seen.add(pair)
        x, y = data.geom_xpos[foot, :2]
        yield TopContact(tick, feet[foot], boxes[box], float(x), float(y))


def summarize_top_contacts(samples: list[TopContact], period_s: float) -> dict:
    """Aggregate contiguous contact samples, without bridging gaps between contacts."""
    bouts = []
    previous = {}
    counts = Counter()
    motion_intervals = 0
    integrated_speed_sq = 0.0
    for sample in samples:
        pair = (sample.foot, sample.obstacle)
        old, bout = previous.get(pair, (None, None))
        if old is None or sample.tick != old.tick + 1:
            counts[pair] += 1
            bout = {
                **asdict(sample),
                "start_s": sample.tick * period_s,
                "duration_s": 0.0,
                "foot_center_travel_m": 0.0,
                "foot_center_integrated_speed_sq_m2_s": 0.0,
            }
            bouts.append(bout)
        else:
            travel_m = hypot(sample.foot_x_m - old.foot_x_m, sample.foot_y_m - old.foot_y_m)
            speed_sq_integral = travel_m**2 / period_s
            bout["foot_center_travel_m"] += travel_m
            bout["foot_center_integrated_speed_sq_m2_s"] += speed_sq_integral
            integrated_speed_sq += speed_sq_integral
            motion_intervals += 1
        bout["duration_s"] = (sample.tick - bout["tick"] + 1) * period_s
        previous[pair] = sample, bout
    return {
        "top_contact_bouts": len(bouts),
        "total_foot_contact_s": sum(bout["duration_s"] for bout in bouts),
        "repeat_bouts_same_foot_and_obstacle": sum(count - 1 for count in counts.values()),
        "foot_center_motion_intervals": motion_intervals,
        "foot_center_integrated_speed_sq_m2_s": integrated_speed_sq,
        "foot_center_rms_speed_m_s": (
            sqrt(integrated_speed_sq / (motion_intervals * period_s)) if motion_intervals else None
        ),
        "bouts": bouts,
    }
