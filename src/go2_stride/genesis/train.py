"""Train a proprioceptive Go2 policy with the repository's PPO implementation."""

import argparse
import json
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from time import monotonic

import torch

from go2_stride.genesis.continuation import (
    ALLOWED_POLICY_SETTINGS,
    CONFIG_SECTIONS,
    build_model_settings,
    compatible_control,
    read_settings,
)
from go2_stride.genesis.terrain_commands import maneuver_step_counts
from go2_stride.rl.policy import (
    ActorCritic,
    forward_grid_config,
    initialize_forward_grid,
    load_policy,
    save_policy,
)
from go2_stride.rl.ppo import PPO, ActorSupervision, PPOConfig, RolloutBuffer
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


def _crossing_reference_targets(
    commands: torch.Tensor,
    crossing_envs: torch.Tensor,
    min_speed_m_s: float,
    initial_actions: torch.Tensor,
    crossing_actions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace labels for straight terrain crossings within the same motion loss."""
    straight = commands[..., 1:].eq(0).all(dim=-1)
    selected = crossing_envs & straight & (commands[..., 0] >= min_speed_m_s)
    targets = torch.where(selected.unsqueeze(-1), crossing_actions, initial_actions)
    return targets, selected.sum()


@dataclass(frozen=True)
class TrainingConfig:
    num_envs: int = 1024
    iterations: int = 500
    rollout_steps: int = 24
    checkpoint_every: int = 50
    seed: int = 1
    moving_reference_weight: float = 0.0
    standing_reference_weight: float = 0.0
    crossing_reference_min_speed_m_s: float | None = None

    def __post_init__(self) -> None:
        if min(self.num_envs, self.iterations, self.rollout_steps, self.checkpoint_every) < 1:
            raise ValueError(
                "Environment, iteration, rollout, and checkpoint counts must be positive"
            )
        if self.seed < 0:
            raise ValueError("The training seed must be nonnegative")
        if not isfinite(self.moving_reference_weight) or self.moving_reference_weight < 0:
            raise ValueError("Moving reference weight must be finite and nonnegative")
        if not isfinite(self.standing_reference_weight) or self.standing_reference_weight < 0:
            raise ValueError("Standing reference weight must be finite and nonnegative")
        speed = self.crossing_reference_min_speed_m_s
        if speed is not None and (not isfinite(speed) or speed <= 0):
            raise ValueError("Crossing reference speed must be finite and positive")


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
    parser.add_argument(
        "--moving-reference-weight",
        type=float,
        help="Fit nonzero motion commands to bounded reference actions (default: --init-policy)",
    )
    parser.add_argument(
        "--auxiliary-reference-policy",
        "--standing-reference-policy",
        type=Path,
        help="Frozen teacher for settled flat standing or straight terrain crossings",
    )
    parser.add_argument(
        "--crossing-reference-min-speed-m-s",
        type=float,
        help="Use the auxiliary teacher for straight non-flat motion at or above this speed",
    )
    parser.add_argument(
        "--standing-reference-weight",
        type=float,
        help="Mean squared action penalty on flat steps eligible for stand_nominal_pose",
    )
    parser.add_argument("--actor-history", choices=("none", "window", "gru", "ssm"))
    parser.add_argument("--history-size", type=int, help="Window length or recurrent state width")
    parser.add_argument(
        "--init-policy", type=Path, help="Initialize model weights from a checkpoint"
    )
    initializer = parser.add_mutually_exclusive_group()
    initializer.add_argument(
        "--init-forward-grid",
        action="store_true",
        help="Re-grid the forward-height probes of a probe-encoder checkpoint",
    )
    initializer.add_argument(
        "--init-actor-only",
        action="store_true",
        help="Copy the actor and initialize a fresh critic when the critic input width differs",
    )
    parser.add_argument(
        "--allow-action-scale-change",
        action="store_true",
        help="Accept a different action scale when continuing from --init-policy",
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
        for field in (
            "num_envs",
            "iterations",
            "rollout_steps",
            "seed",
            "moving_reference_weight",
            "standing_reference_weight",
            "crossing_reference_min_speed_m_s",
        )
        if getattr(args, field) is not None
    }
    training = TrainingConfig(**(settings.get("training", {}) | overrides))
    environment = VelocityTrackingConfig(**settings.get("environment", {}))
    terrain = TerrainCurriculumConfig(**settings["terrain"]) if "terrain" in settings else None
    ppo_settings = dict(settings.get("ppo", {}))
    sagittal_augmentation = ppo_settings.pop("sagittal_augmentation", False)
    if type(sagittal_augmentation) is not bool:
        parser.error("sagittal_augmentation must be a boolean")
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
    if sagittal_augmentation and policy_config.actor_history not in ("none", "window", "gru"):
        parser.error("Sagittal augmentation requires an MLP, window or GRU actor")
    initial_policy = None
    initial_checkpoint_sha256 = None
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
            window_widths = initial_policy.config.window_hidden_sizes
            if "window_hidden_sizes" not in policy_settings:
                policy_config = replace(policy_config, window_hidden_sizes=window_widths)
                flat_policy_config = replace(flat_policy_config, window_hidden_sizes=window_widths)
        compatible = (policy_config, flat_policy_config)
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
        if args.init_actor_only:
            policy_compatible = any(
                replace(initial_policy.config, critic_obs_size=config.critic_obs_size) == config
                for config in compatible
            )
        else:
            policy_compatible = initial_policy.config in compatible
        if not policy_compatible or not compatible_control(
            initial_control, control, allow_action_scale=args.allow_action_scale_change
        ):
            parser.error(
                "The initial checkpoint must match the training policy and control settings"
            )
    elif args.allow_action_scale_change:
        parser.error("--allow-action-scale-change requires --init-policy")

    if training.moving_reference_weight and (
        initial_policy is None or args.init_forward_grid or policy_config.actor_history != "none"
    ):
        parser.error("Motion supervision requires a stateless --init-policy with the same inputs")
    crossing_speed = training.crossing_reference_min_speed_m_s
    if crossing_speed is not None and (not training.moving_reference_weight or terrain is None):
        parser.error("Crossing supervision requires terrain and a positive moving reference weight")
    if crossing_speed is not None and crossing_speed > control.forward_speed_limit_m_s:
        parser.error("Crossing reference speed exceeds the forward command limit")
    use_standing = training.standing_reference_weight > 0
    use_auxiliary = use_standing or crossing_speed is not None
    if use_auxiliary != (args.auxiliary_reference_policy is not None):
        parser.error("Provide an auxiliary teacher together with standing or crossing supervision")
    if use_standing:
        if not environment.stand_nominal_pose or policy_config.actor_history != "none":
            parser.error("Standing supervision requires stand_nominal_pose and a stateless actor")
        if (
            control.base_height_range_m is None
            and abs(environment.base_height_target_m - control.standing_height_target_m) > 1e-6
        ):
            parser.error("Fixed-height supervision requires the nominal standing height target")
    auxiliary_teacher = None
    if args.auxiliary_reference_policy is not None:
        with args.auxiliary_reference_policy.open("rb") as checkpoint:
            auxiliary_sha256 = file_digest(checkpoint, "sha256").hexdigest()
            checkpoint.seek(0)
            auxiliary_teacher, auxiliary_control = load_policy(checkpoint)
        if auxiliary_teacher.config != policy_config or auxiliary_control != control:
            parser.error("The auxiliary teacher must match the training policy and control")
    if ppo_config.freeze_actor_normalizer and (
        initial_policy is None
        or args.init_forward_grid
        or initial_policy.actor_normalizer is None
        or initial_policy.actor_normalizer.count.item() <= 0
    ):
        parser.error("Freezing actor statistics requires a normalized, trained initial actor")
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
                else:
                    policy.actor.load_state_dict(initial_policy.actor.state_dict())
                if policy.actor_normalizer is not None and not args.init_forward_grid:
                    policy.actor_normalizer.load_state_dict(
                        initial_policy.actor_normalizer.state_dict()
                    )
                if not args.init_forward_grid:
                    with torch.no_grad():
                        policy.log_std.copy_(initial_policy.log_std)
        reference = (
            deepcopy(policy).requires_grad_(False).eval()
            if training.moving_reference_weight
            else None
        )
        reflection = None
        if sagittal_augmentation:
            reflection = Go2SagittalReflection(
                control,
                policy.log_std,
                HEIGHT_PROBES_M if terrain is not None else (),
                actor_probes=policy_config.forward_height_probes_m,
            )
        learner = PPO(policy.train(), ppo_config, reflection=reflection)
        rollout = RolloutBuffer(training.rollout_steps, env.num_envs, policy_config, env.device)
        sampled_commands = env.commands.new_empty((training.rollout_steps, *env.commands.shape))
        if auxiliary_teacher is not None:
            auxiliary_teacher.to(env.device).requires_grad_(False).eval()
        if use_standing:
            sampled_standing = torch.empty_like(rollout.rewards, dtype=torch.bool)
            # Terrain kinds are fixed per environment even as courses advance.
            flat_envs = ~env.terrain.crossing if env.terrain is not None else None
        maneuver_phase = env.terrain_maneuver_phase
        sampled_phases = (
            maneuver_phase.new_empty((training.rollout_steps, env.num_envs))
            if maneuver_phase is not None
            else None
        )

        sampled_obstacle_onsets = (
            env.commands.new_empty((training.rollout_steps, env.num_envs, 2))
            if sampled_phases is not None and terrain.maneuver_obstacles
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
        if use_standing:
            config["standing_checkpoint"] = args.auxiliary_reference_policy.name
            config["standing_checkpoint_sha256"] = auxiliary_sha256
        if crossing_speed is not None:
            config["crossing_checkpoint"] = args.auxiliary_reference_policy.name
            config["crossing_checkpoint_sha256"] = auxiliary_sha256
        if sagittal_augmentation:
            config["ppo"]["sagittal_augmentation"] = True
        if env.terrain is not None:
            config["terrain"] = asdict(terrain) | {
                "kind_order": env.terrain.kinds,
                "critic_probe_offsets_xy_m": HEIGHT_PROBES_M,
                "courses": env.terrain.courses,
            }
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        start = monotonic()
        actor_state = policy.initial_actor_state((env.num_envs,))
        if reflection is None:
            mirrored_actor_state = None
        elif policy_config.actor_history == "window":
            # A window state holds past observations, so mirror every frame. It is
            # all zeros at initialization, but reflecting explicitly keeps the two
            # rollouts consistent if that ever changes.
            mirrored_actor_state = reflection.actor(policy.initial_actor_state((env.num_envs,)))
        else:
            # A learned GRU state has no fixed left/right coordinate transform.
            mirrored_actor_state = policy.initial_actor_state((env.num_envs,))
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
                        if use_standing:
                            # Use the just-completed transition, before resets or command changes.
                            sampled_standing[step].copy_(outcome.nominal_pose_eligible)
                        if sampled_obstacle_onsets is not None:
                            sampled_obstacle_onsets[step].copy_(outcome.obstacle_stop_onsets)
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
                supervision = {}
                if auxiliary_teacher is not None:
                    auxiliary_actions = auxiliary_teacher(rollout.actor_obs)
                if reference is not None:
                    motion_actions = reference(rollout.actor_obs)
                    if crossing_speed is not None:
                        motion_actions, crossing_samples = _crossing_reference_targets(
                            sampled_commands,
                            env.terrain.crossing,
                            crossing_speed,
                            motion_actions,
                            auxiliary_actions,
                        )
                    supervision["actor_supervision"] = ActorSupervision(
                        actions=motion_actions,
                        selected=sampled_commands.ne(0).any(dim=-1),
                        weight=training.moving_reference_weight,
                    )
                if use_standing:
                    if flat_envs is not None:
                        sampled_standing.logical_and_(flat_envs)
                    supervision["standing_reference"] = ActorSupervision(
                        actions=auxiliary_actions,
                        selected=sampled_standing,
                        weight=training.standing_reference_weight,
                    )
                metrics = learner.update(rollout, **supervision)
                if crossing_speed is not None:
                    metrics["crossing_reference_samples"] = crossing_samples.item()
                metrics.update(
                    iteration=iteration,
                    mean_reward=rollout.rewards.mean().item(),
                    falls=falls.item(),
                    tracking_rmse=(errors / count).sqrt().tolist(),
                    command_step_counts=_command_step_counts(sampled_commands),
                    transitions=iteration * count,
                    elapsed_s=monotonic() - start,
                )
                if env.terrain is not None:
                    metrics["terrain"] = env.terrain.metrics(sampled_commands)
                    if sampled_phases is not None:
                        metrics["terrain"]["maneuver_command_steps"] = maneuver_step_counts(
                            sampled_phases, env.terrain.kind, env.terrain.kinds
                        )
                    if sampled_obstacle_onsets is not None:
                        starts = sampled_obstacle_onsets.reshape(-1, 2)
                        observed = starts[torch.isfinite(starts[:, 0])].tolist()
                        metrics["terrain"]["obstacle_stop_onsets"] = [
                            {"base_x_m": x, "support_feet": int(support)} for x, support in observed
                        ]
                if (noise_metrics := env.perception_noise_metrics()) is not None:
                    metrics["height_scan_noise"] = noise_metrics
                if (curriculum := env.height_command_curriculum_metrics()) is not None:
                    metrics["height_command_curriculum"] = curriculum
                if (speed_curriculum := env.forward_speed_curriculum_metrics()) is not None:
                    metrics["forward_speed_curriculum"] = speed_curriculum
                if (stall := env.stall_termination_metrics()) is not None:
                    metrics["stall_termination"] = stall
                if (nominal_pose_steps := env.nominal_pose_steps()) is not None:
                    metrics["nominal_pose_steps"] = nominal_pose_steps
                if (landing := env.foot_landing_metrics()) is not None:
                    metrics["foot_landing"] = landing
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
