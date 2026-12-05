"""Collect timed, per-environment teacher or student trajectories in Genesis."""

import torch


def command_frames(protocols, period_s, smoke):
    commands, lengths = [], []
    for schedule in protocols.values():
        segments = [
            (
                2 if smoke else round(segment.duration_s / period_s),
                (segment.vx_m_s, segment.vy_m_s, segment.wz_rad_s),
            )
            for segment in schedule
        ]
        frames = [command for ticks, command in segments for _ in range(ticks)]
        commands.append(frames)
        lengths.append(len(frames))
    horizon = max(lengths)
    return torch.tensor([row + [(0, 0, 0)] * (horizon - len(row)) for row in commands]), lengths


@torch.no_grad()
def collect_rollouts(env, teacher, protocols, smoke, student=None, terrain_levels=None):
    """Keep teacher state synchronized with the applied rollout and stop at its first end."""
    commands, lengths = command_frames(protocols, env.control.period_s, smoke)
    commands = commands.to(env.commands)
    lengths = torch.tensor(lengths, device=env.device)
    assert commands.shape[0] == env.num_envs
    active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    if terrain_levels is not None:
        env.terrain.level.copy_(torch.as_tensor(terrain_levels, device=env.device))
    env._reset(active)
    env.state = env._read_state()
    frames = env.observations()[0]
    state = teacher.start(frames)
    student_state = student.initial_actor_state((env.num_envs,)) if student is not None else None

    batch = []
    for tick, command in enumerate(commands.transpose(0, 1)):
        active &= tick < lengths
        if not active.any():
            break
        env.commands.copy_(command)
        frames, _ = env.observations()
        target, state = teacher.step(frames, state)
        applied = target
        if student is not None:
            mean, student_state = student.actor_step(frames, student_state)
            applied = mean.tanh()
        assert bool(torch.isfinite(frames[active]).all() and torch.isfinite(target[active]).all())
        batch.append((frames, target, active.clone(), state[0]))
        transition = env.step(applied)
        active &= ~(transition.terminated | transition.truncated)
    return tuple(torch.stack(channel) for channel in zip(*batch, strict=True))
