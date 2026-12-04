"""Train a proprioceptive Go2 policy with the repository's PPO implementation."""

import argparse
import json
import tomllib
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from time import monotonic

import torch

from go2_stride.interface import OBSERVATION_SIZE, ControlConfig
from go2_stride.rl.lateral_mirror import reflect_joints
from go2_stride.rl.policy import (
    ActorCritic,
    PolicyConfig,
    initialize_window_from_mlp,
    initialize_window_with_forward_height,
    load_policy,
    proprioceptive_window_config,
    save_policy,
)
from go2_stride.rl.ppo import PPO, PPOConfig, RolloutBuffer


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
    parser.add_argument("--actor-history", choices=("none", "window", "gru"))
    parser.add_argument("--history-size", type=int, help="Window length or GRU hidden width")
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
    from go2_stride.genesis.terrain import HEIGHT_PROBES_M, TerrainCurriculumConfig
    from go2_stride.mujoco.terrain import KINDS

    settings = {} if args.config is None else tomllib.loads(args.config.read_text())
    unknown = settings.keys() - {"training", "environment", "terrain", "control", "policy", "ppo"}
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
    ppo_config = replace(
        PPOConfig(minibatch_size=2048, entropy_coef=0.004), **settings.get("ppo", {})
    )
    control = ControlConfig(**settings.get("control", {}))
    if ppo_config.lateral_mirror_coef:
        nominal = torch.tensor(control.nominal_joint_pos_rad, dtype=torch.float64)
        if not torch.equal(nominal, reflect_joints(nominal)):
            parser.error("Lateral mirror loss requires left/right symmetric nominal joint angles")
    policy_settings = settings.get("policy", {})
    allowed_policy_settings = {
        "actor_history",
        "history_size",
        "forward_height_probes_m",
        "forward_height_contrast_scale",
        "hidden_sizes",
        "initial_std",
        "normalize_observations",
    }
    if unknown_policy_settings := policy_settings.keys() - allowed_policy_settings:
        parser.error(f"Unknown policy settings: {', '.join(sorted(unknown_policy_settings))}")
    policy_overrides = {
        field: getattr(args, field)
        for field in ("actor_history", "history_size")
        if getattr(args, field) is not None
    }
    actor_obs_size = OBSERVATION_SIZE + len(policy_settings.get("forward_height_probes_m", ()))
    flat_policy_config = PolicyConfig(
        actor_obs_size=actor_obs_size,
        critic_obs_size=actor_obs_size + 3,
        **(policy_settings | policy_overrides),
    )
    policy_config = (
        replace(
            flat_policy_config,
            critic_obs_size=flat_policy_config.critic_obs_size + len(HEIGHT_PROBES_M),
        )
        if terrain is not None
        else flat_policy_config
    )
    initial_policy = None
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
    if args.init_policy is not None:
        initial_policy, initial_control = load_policy(args.init_policy)
        if policy_config.actor_history == "window":
            window_widths = (
                initial_policy.config.hidden_sizes
                if args.init_window_from_mlp
                else initial_policy.config.window_hidden_sizes
            )
            policy_config = replace(policy_config, window_hidden_sizes=window_widths)
            flat_policy_config = replace(flat_policy_config, window_hidden_sizes=window_widths)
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
        if initial_policy.config not in compatible or initial_control != control:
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
                if args.init_forward_height:
                    initialize_window_with_forward_height(policy, initial_policy)
                elif args.init_window_from_mlp:
                    initialize_window_from_mlp(policy.actor, initial_policy.actor)
                else:
                    policy.actor.load_state_dict(initial_policy.actor.state_dict())
                if policy.actor_normalizer is not None and not args.init_forward_height:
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
                if not args.init_forward_height:
                    with torch.no_grad():
                        policy.log_std.copy_(initial_policy.log_std)
        learner = PPO(policy.train(), ppo_config)
        rollout = RolloutBuffer(training.rollout_steps, env.num_envs, policy_config, env.device)
        sampled_commands = env.commands.new_empty((training.rollout_steps, *env.commands.shape))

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
            if args.init_window_from_mlp:
                config["init_window_from_mlp"] = True
            if args.init_forward_height:
                config["init_forward_height"] = True
        if env.terrain is not None:
            config["terrain"] = asdict(terrain) | {
                "kind_order": KINDS,
                "critic_probe_offsets_xy_m": HEIGHT_PROBES_M,
                "courses": env.terrain.courses,
            }
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        start = monotonic()
        actor_state = policy.initial_actor_state((env.num_envs,))
        with (args.output / "training.jsonl").open("w", buffering=1) as log:
            for iteration in range(1, training.iterations + 1):
                rollout.initial_actor_state = actor_state
                errors = torch.zeros(3, device=env.device)
                falls = torch.zeros((), device=env.device, dtype=torch.long)
                for step in range(training.rollout_steps):
                    with torch.no_grad():
                        actor_obs, critic_obs = env.observations()
                        sampled_commands[step].copy_(env.commands)
                        sample = learner.sample(actor_obs, critic_obs, actor_state)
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
                        actor_state = policy.reset_actor_state(
                            sample.next_actor_state, outcome.terminated | outcome.truncated
                        )
                        errors += outcome.tracking_error_sq.sum(dim=0)
                        falls += outcome.fell.sum()

                count = training.rollout_steps * env.num_envs
                metrics = learner.update(rollout)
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
                if env.terrain is not None:
                    metrics["terrain"] = env.terrain.metrics()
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
