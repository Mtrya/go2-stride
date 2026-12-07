"""Common placement of terrain-height probes in the Go2 heading frame."""

from math import isclose, isfinite

import torch

HEIGHT_PROBES_M = tuple((x, y) for x in (-0.25, 0.0, 0.25, 0.5) for y in (-0.18, 0.0, 0.18))


def height_grid_probes(
    x_m: tuple[float, ...], y_m: tuple[float, ...]
) -> tuple[tuple[float, float], ...]:
    """Flatten a regular heading-frame grid with forward rows and leftward columns."""
    for axis in (x_m, y_m):
        if len(axis) < 2 or not all(map(isfinite, axis)):
            raise ValueError("Each height grid axis needs at least two finite coordinates")
        spacing = axis[1] - axis[0]
        if spacing <= 0 or any(
            not isclose(b - a, spacing, rel_tol=1e-6) for a, b in zip(axis, axis[1:])
        ):
            raise ValueError("Height grid coordinates must increase at regular intervals")
    if y_m != tuple(-y for y in reversed(y_m)):
        raise ValueError("Height grid columns must have paired left/right offsets")
    return tuple((x, y) for x in x_m for y in y_m)


def height_grid_shape(probes: tuple[tuple[float, float], ...]) -> tuple[int, int]:
    x_m = tuple(dict.fromkeys(x for x, _ in probes))
    y_m = tuple(dict.fromkeys(y for _, y in probes))
    if probes != height_grid_probes(x_m, y_m):
        raise ValueError("CNN height probes must form a complete grid ordered by x, then y")
    return len(x_m), len(y_m)


def scale_height_contrast(heights, scale: float):
    """Scale differences between probes while retaining their common height."""
    if scale == 1.0:
        return heights
    reference = (
        heights.mean(-1, True)
        if isinstance(heights, torch.Tensor)
        else heights.mean(axis=-1, keepdims=True)
    )
    return reference + (heights - reference) * scale


def mask_forward_scan(observations, base_height_m, mask, proprioceptive_size: int):
    """Replace the actor scan with the flat-ground substitute on selected rows."""
    proprioception = observations[..., :proprioceptive_size]
    scan = observations[..., proprioceptive_size:]
    scan = torch.where(mask[..., None], base_height_m[..., None], scan)
    return torch.cat((proprioception, scan), dim=-1)


def heading_probe_positions_xy(
    base_pos_m: torch.Tensor, quat_wxyz: torch.Tensor, offsets_xy_m: torch.Tensor
) -> torch.Tensor:
    """Project forward/left offsets onto world XY, independent of pitch and roll."""
    w, x, y, z = quat_wxyz.unbind(dim=-1)
    heading = torch.stack((1 - 2 * (y.square() + z.square()), 2 * (w * z + x * y)), dim=-1)
    forward = torch.nn.functional.normalize(heading, dim=-1)
    left = torch.stack((-forward[..., 1], forward[..., 0]), dim=-1)
    return (
        base_pos_m[..., None, :2]
        + offsets_xy_m[:, :1] * forward[..., None, :]
        + offsets_xy_m[:, 1:] * left[..., None, :]
    )
