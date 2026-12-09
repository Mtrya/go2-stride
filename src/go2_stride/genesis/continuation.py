"""Check a training config against an ``--init-policy`` checkpoint.

The Genesis trainer requires a continuation checkpoint to use the same control
settings and actor network as the run. Extracting that rule here lets a config
be verified before a training budget is spent, and lets CI check the config
without installing Genesis. ``go2_stride.genesis.train.main`` builds its model
settings with :func:`build_model_settings`, so the preflight and the actual
entry point cannot silently disagree.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from go2_stride.interface import ControlConfig
from go2_stride.perception import HEIGHT_PROBES_M, height_grid_probes
from go2_stride.rl.policy import PolicyConfig, forward_grid_config, load_policy

CONFIG_SECTIONS = frozenset({"training", "environment", "terrain", "control", "policy", "ppo"})
ALLOWED_POLICY_SETTINGS = frozenset(
    {
        "actor_history",
        "history_size",
        "forward_height_probes_m",
        "forward_height_grid_m",
        "forward_height_contrast_scale",
        "forward_height_encoder",
        "forward_height_encoder_sizes",
        "hidden_sizes",
        "window_hidden_sizes",
        "initial_std",
        "normalize_observations",
    }
)


@dataclass(frozen=True)
class ModelSettings:
    """Control and policy dataclasses derived from one training config."""

    control: ControlConfig
    flat_policy_config: PolicyConfig
    policy_config: PolicyConfig


def read_settings(path: str | Path) -> dict:
    """Parse a training TOML file; callers validate sections with CONFIG_SECTIONS."""
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def build_model_settings(
    settings: dict,
    *,
    terrain_probe_count: int = 0,
    actor_history: str | None = None,
    history_size: int | None = None,
) -> ModelSettings:
    """Build the control and policy settings a Genesis run would use.

    ``terrain_probe_count`` is the number of privileged critic height probes
    added when the config has a ``[terrain]`` section. The trainer accepts a
    checkpoint matching either the terrain critic config or the flat config;
    a flat-ground checkpoint can only match the latter.
    """
    policy_settings = dict(settings.get("policy", {}))
    unknown = policy_settings.keys() - ALLOWED_POLICY_SETTINGS
    if unknown:
        raise ValueError(f"Unknown policy settings: {', '.join(sorted(unknown))}")
    if "forward_height_grid_m" in policy_settings:
        if "forward_height_probes_m" in policy_settings:
            raise ValueError("Choose a forward height grid or an explicit probe list")
        grid = policy_settings.pop("forward_height_grid_m")
        if not isinstance(grid, dict) or set(grid) != {"x", "y"}:
            raise ValueError("The forward height grid requires x and y coordinate arrays")
        policy_settings["forward_height_probes_m"] = height_grid_probes(
            tuple(grid["x"]), tuple(grid["y"])
        )
    overrides = {
        field: value
        for field, value in (
            ("actor_history", actor_history),
            ("history_size", history_size),
        )
        if value is not None
    }
    control = ControlConfig(**settings.get("control", {}))
    actor_obs_size = control.proprioceptive_size + len(
        policy_settings.get("forward_height_probes_m", ())
    )
    flat_policy_config = PolicyConfig(
        actor_obs_size=actor_obs_size,
        critic_obs_size=actor_obs_size + 3,
        **(policy_settings | overrides),
    )
    policy_config = (
        replace(
            flat_policy_config,
            critic_obs_size=flat_policy_config.critic_obs_size + terrain_probe_count,
        )
        if terrain_probe_count
        else flat_policy_config
    )
    return ModelSettings(control, flat_policy_config, policy_config)


def _differences(label: str, expected: object, actual: object) -> list[dict]:
    """List differing dataclass fields as ``{field, checkpoint, config}``."""
    expected_fields = asdict(expected)
    actual_fields = asdict(actual)
    return [
        {"field": f"{label}.{key}", "checkpoint": expected_fields[key], "config": value}
        for key, value in actual_fields.items()
        if expected_fields.get(key) != value
    ]


def _contains_height_range(
    initial: tuple[float, float] | None, requested: tuple[float, float] | None
) -> bool:
    """A wider requested height range still covers every command the checkpoint saw."""
    if initial is None or requested is None:
        return initial == requested
    return requested[0] <= initial[0] and initial[1] <= requested[1]


def compatible_control(
    initial: ControlConfig, requested: ControlConfig, *, allow_action_scale: bool = False
) -> bool:
    """Allow wider forward-speed and height-command ranges with unchanged behavior.

    ``allow_action_scale`` accepts a different action scale for deliberate warm-start
    experiments; this changes the meaning of every action and is not behavior-preserving.
    """
    expected = replace(
        initial,
        forward_speed_limit_m_s=requested.forward_speed_limit_m_s,
        base_height_range_m=requested.base_height_range_m,
    )
    if allow_action_scale:
        expected = replace(expected, action_scale_rad=requested.action_scale_rad)
    return (
        initial.forward_speed_limit_m_s <= requested.forward_speed_limit_m_s
        and _contains_height_range(initial.base_height_range_m, requested.base_height_range_m)
        and expected == requested
    )


def continuation_report(
    config_path: str | Path,
    checkpoint_path: str | Path,
    *,
    forward_grid: bool = False,
    actor_only: bool = False,
    allow_action_scale: bool = False,
) -> dict:
    """Report whether ``--init-policy`` would accept a checkpoint for a config.

    This mirrors the compatibility rule in ``go2_stride.genesis.train.main``:
    the checkpoint's policy config must be one of ``(policy_config,
    flat_policy_config)`` and its control config must be compatible with the run.
    A flat-ground checkpoint is compared against ``flat_policy_config``,
    which the trainer also accepts when terrain adds privileged critic probes.
    With ``forward_grid``, the checkpoint may instead carry a different
    forward-height probe grid, as accepted by ``--init-forward-grid``.
    With ``actor_only``, the checkpoint may carry a different critic input
    width, as accepted by ``--init-actor-only``; the actor state is copied and
    the critic is initialized fresh.
    With ``allow_action_scale``, the checkpoint may carry a different action
    scale; this is a deliberate warm-start experiment and changes the meaning
    of every action.
    """
    settings = read_settings(config_path)
    if unknown := settings.keys() - CONFIG_SECTIONS:
        raise ValueError(f"Unknown config sections: {', '.join(sorted(unknown))}")
    has_terrain = "terrain" in settings
    model = build_model_settings(
        settings, terrain_probe_count=len(HEIGHT_PROBES_M) if has_terrain else 0
    )
    initial_policy, initial_control = load_policy(checkpoint_path)
    mismatches = (
        []
        if compatible_control(
            initial_control, model.control, allow_action_scale=allow_action_scale
        )
        else _differences("control", initial_control, model.control)
    )
    if allow_action_scale:
        mismatches = [
            entry
            for entry in mismatches
            if entry["field"] != "control.action_scale_rad"
        ]
    configs = (model.policy_config, model.flat_policy_config)
    if forward_grid:
        if model.policy_config.actor_history != "none":
            raise ValueError("--init-forward-grid requires an MLP actor with a probe encoder")
        if (
            model.policy_config.forward_height_probes_m
            == initial_policy.config.forward_height_probes_m
        ):
            raise ValueError("--init-forward-grid requires a checkpoint with a different grid")
        configs = tuple(
            forward_grid_config(config, initial_policy.config.forward_height_probes_m)
            for config in configs
        )
    policy_checks = [
        (config, _differences("policy", initial_policy.config, config)) for config in configs
    ]
    expected_policy, policy_mismatches = min(policy_checks, key=lambda check: len(check[1]))
    if actor_only:
        policy_mismatches = [
            entry for entry in policy_mismatches if entry["field"] != "policy.critic_obs_size"
        ]
    mismatches += policy_mismatches
    return {
        "config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "has_terrain": has_terrain,
        "actor_only": actor_only,
        "allow_action_scale": allow_action_scale,
        "compatible": not mismatches,
        "mismatches": mismatches,
        "control": asdict(model.control),
        "policy": asdict(expected_policy),
    }
