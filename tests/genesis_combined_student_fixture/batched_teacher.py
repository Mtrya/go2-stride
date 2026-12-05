"""Score the frozen Go2 teacher on one frame per independent Genesis rollout."""

import torch


def smooth(progress):
    progress = progress.clamp(0, 1)
    return progress.square() * (3 - 2 * progress)


class BatchedTeacher:
    """Reuse the frozen checkpoint actors and keep separate stand timers for each row."""

    def __init__(self, standing, left, right, control, onset=0.30, combined=None):
        self.standing = standing
        self.left = left
        self.right = right
        self.command_scales = control.observation_scales.command
        self.onset = onset
        self.combined = combined

    def start(self, observations):
        return (
            observations.new_zeros((len(observations),), dtype=torch.bool),
            observations.new_zeros((len(observations),), dtype=torch.long),
        )

    @torch.no_grad()
    def step(self, observations, state):
        armed, ticks = state
        standing = self.standing
        policy = standing.policy
        fraction = (observations[:, :3] / policy.scaled_limits).abs().amax(-1)
        outside = fraction >= policy.band
        standing_weight = smooth(1 - fraction / policy.band)
        elapsed = (ticks - standing.delay_steps) / standing.ramp_steps
        startup_weight = torch.where(armed & ~outside, smooth(elapsed), 0)
        next_state = armed | outside, torch.where(armed & ~outside, ticks + 1, 0)
        basic = policy.base(observations)
        modified = basic.lerp(policy.standing(observations), standing_weight[:, None])
        action = basic.lerp(modified, startup_weight[:, None])

        vx, vy, wz = (observations[:, :3] / observations.new_tensor(self.command_scales)).T
        yaw_onset = torch.where(wz < 0, self.onset, 0.0)
        rotation = smooth((wz.abs() - yaw_onset) / (0.40 - yaw_onset))
        translation = 1 - smooth(torch.hypot(vx, vy) / 0.20)
        yaw_weight = rotation * translation
        yaw_target = torch.where(wz[:, None] > 0, self.left(observations), self.right(observations))
        action = action.lerp(yaw_target, yaw_weight[:, None])

        if self.combined is not None:
            reverse = smooth((-vx - 0.10) / 0.20)
            forward = smooth((vx - 0.24) / 0.11) * smooth(vy.abs() / 0.18) * smooth(wz.abs() / 0.35)
            weight = torch.where(vx < 0, reverse, forward)
            action = action.lerp(self.combined(observations), weight[:, None])
        return action, next_state


@torch.no_grad()
def verify_against_scalar(teacher, scalar, observations, schedule):
    """Check identical inputs over sequential startup, motion, multiple stops and rearming."""
    row_states = [scalar.initial_actor_state() for _ in observations]
    batch_state = teacher.start(observations)
    max_error = 0.0
    for commands in schedule:
        frame = observations.clone()
        frame[:, :3] = commands * frame.new_tensor(teacher.command_scales)
        batch_target, batch_state = teacher.step(frame, batch_state)
        scalar_outputs = []
        for index, item in enumerate(frame):
            mean, row_states[index] = scalar.actor_step(item, row_states[index])
            scalar_outputs.append(mean.tanh())
        expected = torch.stack(scalar_outputs)
        difference = (batch_target - expected).abs().max().item()
        max_error = max(max_error, difference)
        torch.testing.assert_close(batch_target, expected, atol=2e-5, rtol=0)
        assert list(zip(*(value.tolist() for value in batch_state), strict=True)) == row_states
    return max_error
