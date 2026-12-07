"""Common placement of terrain-height probes in the Go2 heading frame."""

import torch

HEIGHT_PROBES_M = tuple((x, y) for x in (-0.25, 0.0, 0.25, 0.5) for y in (-0.18, 0.0, 0.18))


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
