"""Development replay conditions shared by the evaluator and its summary."""

COURSES = (
    ("stairs", 0.34, {}),
    ("obstacles", 0.50, {"obstacle_height_m": 0.125}),
    ("rough", 0.50, {}),
    ("rubble", 0.50, {}),
)
WAITS_S = (0.0, 0.3, 0.6, 0.9)
MASK_DURATIONS_S = (0.0, 0.12, 0.30)


def case_label(kind: str, wait_s: float, mask_s: float) -> str:
    return f"{kind}-wait-{wait_s:g}-mask-{mask_s:g}"
