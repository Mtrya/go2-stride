"""Train a proprioceptive Go2 policy with the repository's PPO implementation."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from time import monotonic

import torch

from go2_stride.genesis.actor_reference import configured_actor_references
from go2_stride.genesis.continuation import (
    ALLOWED_POLICY_SETTINGS,
    CONFIG_SECTIONS,
    build_model_settings,
    compatible_control,
    read_settings,
)
from go2_stride.genesis.left_yaw_reference import left_yaw_references
from go2_stride.genesis.left_yaw_supervision import LeftYawSupervision
from go2_stride.genesis.terrain_commands import maneuver_step_counts
from go2_stride.interface import OBSERVATION_SIZE
from go2_stride.rl.policy import (
    ActorCritic,
    forward_grid_config,
    initialize_forward_grid,
    initialize_window_from_mlp,
    initialize_window_with_forward_height,
    load_policy,
    proprioceptive_window_config,
    save_policy,
)
from go2_stride.rl.ppo import PPO, PPOConfig, RolloutBuffer
from go2_stride.rl.symmetry import Go2SagittalReflection


def _command_step_counts(commands: torch.Tensor) -> dict[str, int]:
    commands = commands.flatten(0, 1)
    active_axes = (commands != 0).sum(dim=-1)
    single = active_axes[:, None] == 1
    counts = torch.cat(
        (
            (active_axes == 0).sum().reshape(1),
            (single & (commands > 0)).sum(dim=0),
            (single & (commands < 0)).sum(dim=0),
            (active_axes > 1).sum().reshape(1),
        )
    ).tolist()
    labels = ("stop", "forward", "left", "turn_left", "backward", "right", "turn_right", "combined")
    return dict(zip(labels, counts, strict=True))


def _flat_height_step_counts(
    commands: torch.Tensor,
    heights_m: torch.Tensor,
    flat: torch.Tensor,
    *,
    standing_height_m: float,
) -> dict[str, dict[str, int]]:
    straight = (commands[..., 1:] == 0).all(dim=-1)
    forward = commands[..., 0]
    stopped = flat & straight & (forward == 0)
    slow_forward = flat & straight & (forward > 0) & (forward <= 0.50)
    groups = torch.stack((stopped, slow_forward))
    # Keep the bands disjoint and count transitions before augmentation.
    low = heights_m <= 0.20
    standing = (heights_m - standing_height_m).abs() <= 0.005
    counts = torch.stack((groups, groups & low, groups & standing)).sum(dim=(-2, -1)).T
    return {
        name: dict(zip(("total", "low", "standing"), values, strict=True))
        for name, values in zip(("stop", "slow_forward"), counts.tolist(), strict=True)
    }


HEIGHT_TRANSITIONS = ("stand_to_crouch", "crouch_to_stand", "walk_low_to_stand_height")


def _flat_height_transition_counts(
    commands: torch.Tensor,
    heights_m: torch.Tensor,
    flat: torch.Tensor,
    done: torch.Tensor,
    previous: torch.Tensor | None,
    *,
    standing_height_m: float,
) -> tuple[dict[str, int], torch.Tensor]:
    """Count consecutive eligible policy inputs, including across PPO updates."""
    vx, vy, wz = commands.unbind(dim=-1)
    straight = flat & (vy == 0) & (wz == 0)
    stopped = straight & (vx == 0)
    slow_walk = straight & (vx >= 0.35) & (vx <= 0.45)
    standing = (heights_m - standing_height_m).abs() <= 0.005
    modes = torch.stack(
        (
            stopped & standing,
            stopped & ((heights_m - 0.16).abs() <= 0.005),
            slow_walk & ((heights_m - 0.18).abs() <= 0.005),
            slow_walk & standing,
        )
    )
    outgoing = modes & ~done
    if previous is None:
        previous = torch.zeros_like(outgoing[:, :1])
    predecessors = torch.cat((previous, outgoing[:, :-1]), dim=1)
    changes = torch.stack(
        (
            predecessors[0] & modes[1],
            predecessors[1] & modes[0],
            predecessors[2] & modes[3],
        )
    )
    counts = changes.sum(dim=(-2, -1)).tolist()
    return dict(zip(HEIGHT_TRANSITIONS, counts, strict=True)), outgoing[:, -1:].clone()


@dataclass(frozen=True)
class TrainingConfig:
    num_envs: int = 1024
    iterations: int = 500
    rollout_steps: int = 24
    checkpoint_every: int = 50
    seed: int = 1

    def __post_init__(self) -> None:
        if min(self.num_envs, self.iterations, self.rollout_steps, self.checkpoint_every) < 1:
            raise ValueError(
                "Environment, iteration, rollout, and checkpoint counts must be positive"
            )
        if self.seed < 0:
            raise ValueError("The training seed must be nonnegative")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Directory for this run")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--config",
        type=Path,
        help="TOML training, environment, terrain, control, policy, and PPO settings",
    )
    parser.add_argument("--num-envs", type=int, help="Override the parallel environment count")
    parser.add_argument("--iterations", type=int, help="Override the number of PPO updates")
    parser.add_argument("--rollout-steps", type=int, help="Override the number of steps per update")
    parser.add_argument("--seed", type=int, help="Override the random seed")
    parser.add_argument("--actor-history", choices=("none", "window", "gru", "ssm"))
    parser.add_argument("--history-size", type=int, help="Window length or recurrent state width")
    parser.add_argument(
        "--init-policy", type=Path, help="Initialize model weights from a checkpoint"
    )
    initializer = parser.add_mutually_exclusive_group()
    initializer.add_argument(
        "--init-window-from-mlp",
        action="store_true",
        help="Initialize a window actor to produce the same actions as the source MLP",
    )
    initializer.add_argument(
        "--init-forward-height",
        action="store_true",
        help="Add zero-initialized forward-height inputs to a proprioceptive window checkpoint",
    )
    initializer.add_argument(
        "--init-forward-grid",
        action="store_true",
        help="Re-grid the forward-height probes of a probe-encoder checkpoint",
    )
    fixed_references = parser.add_mutually_exclusive_group()
    fixed_references.add_argument(
        "--left-yaw-reference-dir", type=Path, help="Load the fixed Go2 references"
    )
    fixed_references.add_argument(
        "--actor-reference-recipe", type=Path, help="JSON mapping of fixed actor reference banks"
    )
    parser.add_argument(
        "--left-yaw-reference-window",
        choices=("entry", "sustained"),
        help="Reference states for the second half of the fixed left-yaw samples",
    )
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for a small local smoke run.")

    try:
        import genesis as gs
    except ModuleNotFoundError as error:
        if error.name != "genesis":
            raise
        parser.error("Install the Genesis extra with uv sync --extra genesis.")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig
    from go2_stride.perception import HEIGHT_PROBES_M

    settings = {} if args.config is None else read_settings(args.config)
    unknown = settings.keys() - CONFIG_SECTIONS
    if unknown:
        parser.error(f"Unknown config sections: {', '.join(sorted(unknown))}")
    overrides = {
        field: getattr(args, field)
        for field in ("num_envs", "iterations", "rollout_steps", "seed")
        if getattr(args, field) is not None
    }
    training = TrainingConfig(**(settings.get("training", {}) | overrides))
    environment = VelocityTrackingConfig(**settings.get("environment", {}))
    terrain = TerrainCurriculumConfig(**settings["terrain"]) if "terrain" in settings else None
    ppo_settings = dict(settings.get("ppo", {}))
    sagittal_augmentation = ppo_settings.pop("sagittal_augmentation", False)
    if type(sagittal_augmentation) is not bool:
        parser.error("sagittal_augmentation must be a boolean")
    left_yaw_supervision_coef = ppo_settings.pop("left_yaw_supervision_coef", 0.0)
    if not isfinite(left_yaw_supervision_coef) or left_yaw_supervision_coef < 0:
        parser.error("left_yaw_supervision_coef must be finite and nonnegative")
    ppo_config = replace(PPOConfig(minibatch_size=2048, entropy_coef=0.004), **ppo_settings)
    policy_settings = settings.get("policy", {})
    if unknown_policy_settings := policy_settings.keys() - ALLOWED_POLICY_SETTINGS:
        parser.error(f"Unknown policy settings: {', '.join(sorted(unknown_policy_settings))}")
    model_settings = build_model_settings(
        settings,
        terrain_probe_count=len(HEIGHT_PROBES_M) if terrain is not None else 0,
        actor_history=args.actor_history,
        history_size=args.history_size,
    )
    control = model_settings.control
    flat_policy_config = model_settings.flat_policy_config
    policy_config = model_settings.policy_config
    if (args.left_yaw_reference_dir is None) != (args.left_yaw_reference_window is None):
        parser.error("Specify both the left-yaw reference directory and its sampling window")
    fixed_reference_requested = bool(args.left_yaw_reference_dir or args.actor_reference_recipe)
    if fixed_reference_requested and (
        args.init_policy is None
        or policy_config.actor_history != "none"
        or left_yaw_supervision_coef
    ):
        parser.error("Fixed actor references require an MLP checkpoint and zero online supervision")
    if args.left_yaw_reference_dir is not None and policy_config.actor_obs_size != OBSERVATION_SIZE:
        parser.error("Left-yaw reference archives require 45-input proprioceptive observations")
    if left_yaw_supervision_coef and (
        args.init_policy is None
        or policy_config.actor_history != "none"
        or policy_config.actor_obs_size != OBSERVATION_SIZE
    ):
        parser.error("Left-yaw supervision requires a proprioceptive MLP checkpoint")
    if sagittal_augmentation and (
        policy_config.actor_history not in ("none", "gru") or left_yaw_supervision_coef
    ):
        parser.error("Sagittal augmentation requires an MLP or GRU without online supervision")
    initial_policy = None
    initial_checkpoint_sha256 = None
    if args.init_window_from_mlp and (
        args.init_policy is None or policy_config.actor_history != "window"
    ):
        parser.error("--init-window-from-mlp requires --init-policy and a window actor")
    if args.init_forward_height and (
        args.init_policy is None
        or policy_config.actor_history != "window"
        or not policy_config.forward_height_probes_m
    ):
        parser.error("--init-forward-height requires --init-policy and a window with height probes")
    if args.init_forward_grid and (
        args.init_policy is None
        or policy_config.actor_history != "none"
        or not policy_config.forward_height_encoder_sizes
    ):
        parser.error(
            "--init-forward-grid requires --init-policy and an MLP actor with a probe encoder"
        )
    if args.init_policy is not None:
        with args.init_policy.open("rb") as checkpoint:
            initial_checkpoint_sha256 = file_digest(checkpoint, "sha256").hexdigest()
            checkpoint.seek(0)
            initial_policy, initial_control = load_policy(checkpoint)
        if policy_config.actor_history == "window":
            window_widths = (
                initial_policy.config.hidden_sizes
                if args.init_window_from_mlp
                else initial_policy.config.window_hidden_sizes
            )
            if "window_hidden_sizes" not in policy_settings:
                policy_config = replace(policy_config, window_hidden_sizes=window_widths)
                flat_policy_config = replace(flat_policy_config, window_hidden_sizes=window_widths)
            elif args.init_window_from_mlp and policy_config.window_hidden_sizes != window_widths:
                parser.error(
                    "--init-window-from-mlp requires window widths matching the source MLP"
                )
        compatible = (policy_config, flat_policy_config)
        if args.init_window_from_mlp:
            compatible = tuple(
                replace(
                    config,
                    actor_history="none",
                    history_size=0,
                    window_hidden_sizes=initial_policy.config.window_hidden_sizes,
                )
                for config in compatible
            )
        if args.init_forward_height:
            compatible = (proprioceptive_window_config(policy_config),)
        if args.init_forward_grid:
            if (
                policy_config.forward_height_probes_m
                == initial_policy.config.forward_height_probes_m
            ):
                parser.error("--init-forward-grid requires a checkpoint with a different grid")
            compatible = tuple(
                forward_grid_config(config, initial_policy.config.forward_height_probes_m)
                for config in (policy_config, flat_policy_config)
            )
        if initial_policy.config not in compatible or not compatible_control(
            initial_control, control
        ):
            parser.error(
                "The initial checkpoint must match the training policy and control settings"
            )

    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    gs.init(backend=gs.cuda if args.device == "cuda" else gs.cpu, seed=training.seed)
    torch.manual_seed(training.seed)
    try:
        env = Go2VelocityTracking(
            training.num_envs,
            control,
            environment,
            terrain,
            training.seed,
            forward_height_probes_m=policy_config.forward_height_probes_m,
            forward_height_contrast_scale=policy_config.forward_height_contrast_scale,
        )
        if initial_policy is not None and initial_policy.config == policy_config:
            policy = initial_policy.to(env.device)
        else:
            policy = ActorCritic(policy_config).to(env.device)
            if initial_policy is not None:
                if args.init_forward_grid:
                    initialize_forward_grid(policy, initial_policy)
                elif args.init_forward_height:
                    initialize_window_with_forward_height(policy, initial_policy)
                elif args.init_window_from_mlp:
                    initialize_window_from_mlp(policy.actor, initial_policy.actor)
                else:
                    policy.actor.load_state_dict(initial_policy.actor.state_dict())
                if (
                    policy.actor_normalizer is not None
                    and not args.init_forward_height
                    and not args.init_forward_grid
                ):
                    policy.actor_normalizer.load_state_dict(
                        initial_policy.actor_normalizer.state_dict()
                    )
                if (
                    args.init_window_from_mlp
                    and initial_policy.config.critic_obs_size == policy_config.critic_obs_size
                ):
                    policy.critic.load_state_dict(initial_policy.critic.state_dict())
                    if policy.critic_normalizer is not None:
                        policy.critic_normalizer.load_state_dict(
                            initial_policy.critic_normalizer.state_dict()
                        )
                if not args.init_forward_height and not args.init_forward_grid:
                    with torch.no_grad():
                        policy.log_std.copy_(initial_policy.log_std)
        replays = ()
        reference_manifest = None
        if args.left_yaw_reference_dir is not None:
            replays, reference_manifest = left_yaw_references(
                args.left_yaw_reference_dir,
                policy,
                args.left_yaw_reference_window == "sustained",
                training.seed,
            )
        if args.actor_reference_recipe is not None:
            replays, reference_manifest = configured_actor_references(
                args.actor_reference_recipe, policy, training.seed
            )
        reflection = None
        if sagittal_augmentation:
            reflection = Go2SagittalReflection(
                control,
                policy.log_std,
                HEIGHT_PROBES_M if terrain is not None else (),
                actor_probes=policy_config.forward_height_probes_m,
            )
        learner = PPO(policy.train(), ppo_config, replays, reflection=reflection)
        left_yaw_supervision = None
        if left_yaw_supervision_coef or control.base_height_range_m is not None:
            flat = (
                torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
                if env.terrain is None
                else ~env.terrain.crossing
            )
        if left_yaw_supervision_coef:
            left_yaw_supervision = LeftYawSupervision(policy, control, left_yaw_supervision_coef)
        rollout = RolloutBuffer(training.rollout_steps, env.num_envs, policy_config, env.device)
        sampled_commands = env.commands.new_empty((training.rollout_steps, *env.commands.shape))
        maneuver_phase = env.terrain_maneuver_phase
        sampled_phases = (
            maneuver_phase.new_empty((training.rollout_steps, env.num_envs))
            if maneuver_phase is not None
            else None
        )

        args.output.mkdir(parents=True, exist_ok=False)
        config = {
            "training": asdict(training),
            "environment": asdict(environment),
            "ppo": asdict(ppo_config),
            "control": asdict(control),
            "policy": asdict(policy_config),
            "physics": env.physics,
            "genesis_version": version("genesis-world"),
            "torch_version": torch.__version__,
            "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        }
        if args.init_policy is not None:
            config["initial_checkpoint"] = args.init_policy.name
            config["initial_checkpoint_sha256"] = initial_checkpoint_sha256
            if args.init_window_from_mlp:
                config["init_window_from_mlp"] = True
            if args.init_forward_height:
                config["init_forward_height"] = True
        if "left_yaw_supervision_coef" in settings.get("ppo", {}):
            config["ppo"]["left_yaw_supervision_coef"] = left_yaw_supervision_coef
        if sagittal_augmentation:
            config["ppo"]["sagittal_augmentation"] = True
        if reference_manifest is not None:
            config["actor_reference"] = reference_manifest
        if env.terrain is not None:
            config["terrain"] = asdict(terrain) | {
                "kind_order": env.terrain.kinds,
                "critic_probe_offsets_xy_m": HEIGHT_PROBES_M,
                "courses": env.terrain.courses,
            }
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        start = monotonic()
        actor_state = policy.initial_actor_state((env.num_envs,))
        mirrored_actor_state = policy.initial_actor_state((env.num_envs,)) if reflection else None
        previous_height_modes = None
        with (args.output / "training.jsonl").open("w", buffering=1) as log:
            for iteration in range(1, training.iterations + 1):
                env.set_training_update(iteration - 1)
                rollout.initial_actor_state = actor_state
                rollout.initial_mirrored_actor_state = mirrored_actor_state
                errors = torch.zeros(3, device=env.device)
                falls = torch.zeros((), device=env.device, dtype=torch.long)
                masked_frames = torch.zeros_like(falls)
                for step in range(training.rollout_steps):
                    with torch.no_grad():
                        if environment.forward_probe_dropout_probability:
                            masked_frames += env.forward_probe_dropout_mask().sum()
                        actor_obs, critic_obs = env.observations()
                        sampled_commands[step].copy_(env.commands)
                        if sampled_phases is not None:
                            sampled_phases[step].copy_(maneuver_phase)
                        sample = learner.sample(actor_obs, critic_obs, actor_state)
                        if reflection is not None and mirrored_actor_state is not None:
                            # A learned GRU state has no fixed left/right coordinate transform.
                            _, mirrored_actor_state = policy.actor_step(
                                reflection.actor(actor_obs), mirrored_actor_state
                            )
                        outcome = env.step(sample.action)
                        next_values = policy.value(outcome.next_critic_obs)
                        rollout.add(
                            actor_obs,
                            critic_obs,
                            sample,
                            outcome.reward,
                            next_values,
                            outcome.terminated,
                            outcome.truncated,
                        )
                        done = outcome.terminated | outcome.truncated
                        actor_state = policy.reset_actor_state(sample.next_actor_state, done)
                        mirrored_actor_state = policy.reset_actor_state(mirrored_actor_state, done)
                        errors += outcome.tracking_error_sq.sum(dim=0)
                        falls += outcome.fell.sum()

                count = training.rollout_steps * env.num_envs
                supervision = (
                    left_yaw_supervision.targets(rollout.actor_obs, sampled_commands, flat)
                    if left_yaw_supervision is not None
                    else None
                )
                metrics = learner.update(rollout, supervision)
                metrics.update(
                    iteration=iteration,
                    mean_reward=rollout.rewards.mean().item(),
                    falls=falls.item(),
                    tracking_rmse=(errors / count).sqrt().tolist(),
                    command_step_counts=_command_step_counts(sampled_commands),
                    transitions=iteration * count,
                    elapsed_s=monotonic() - start,
                )
                if environment.command_min_abs_vx_m_s:
                    vx_magnitudes = sampled_commands[..., 0].abs()
                    minimum = vx_magnitudes.masked_fill(vx_magnitudes == 0, torch.inf).amin().item()
                    metrics["min_sampled_abs_vx_m_s"] = minimum if isfinite(minimum) else None
                if control.base_height_range_m is not None:
                    heights = rollout.actor_obs[..., OBSERVATION_SIZE]
                    metrics["flat_height_command_steps"] = _flat_height_step_counts(
                        sampled_commands,
                        heights,
                        flat,
                        standing_height_m=control.standing_height_target_m,
                    )
                    height_transitions, previous_height_modes = _flat_height_transition_counts(
                        sampled_commands,
                        heights,
                        flat,
                        rollout.terminated | rollout.truncated,
                        previous_height_modes,
                        standing_height_m=control.standing_height_target_m,
                    )
                    metrics["flat_height_command_transitions"] = height_transitions
                if env.terrain is not None:
                    metrics["terrain"] = env.terrain.metrics(sampled_commands)
                    if sampled_phases is not None:
                        metrics["terrain"]["maneuver_command_steps"] = maneuver_step_counts(
                            sampled_phases, env.terrain.kind, env.terrain.kinds
                        )
                if (noise_metrics := env.perception_noise_metrics()) is not None:
                    metrics["height_scan_noise"] = noise_metrics
                if environment.pure_yaw_stance_min_rad_s is not None:
                    metrics["pure_yaw_stance"] = env.pure_yaw_stance_metrics()
                    # The Gaussian's standard deviation is shared across rollout states.
                    metrics["mean_raw_action_std"] = rollout.stds[0, 0].mean().item()
                if environment.turn_entry_flat_envs:
                    metrics["turn_entry"] = env.turn_entry.metrics()
                if environment.forward_probe_dropout_probability:
                    metrics["masked_forward_probe_frames"] = masked_frames.item()
                line = json.dumps(metrics, allow_nan=False)
                log.write(line + "\n")
                if iteration == 1 or iteration % 10 == 0 or iteration == training.iterations:
                    print(line, flush=True)
                if iteration % training.checkpoint_every == 0 or iteration == training.iterations:
                    save_policy(args.output / f"policy-{iteration:04d}.pt", policy, control)
                rollout.clear()
    finally:
        gs.destroy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
