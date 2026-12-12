import mujoco
import numpy as np
import pytest
import torch

from go2_stride.rl.policy import ActorCritic, PolicyConfig
from go2_stride.rl.ppo import PPO, PPOConfig, RolloutBuffer, generalized_advantage_estimate


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("teach_standing", [False, True])
def test_action_supervision_learns_from_labeled_states_only(mirror, teach_standing):
    from go2_stride.interface import ControlConfig
    from go2_stride.rl.ppo import ActorSupervision
    from go2_stride.rl.symmetry import Go2SagittalReflection

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(53)
        control = ControlConfig()
        shape = PolicyConfig(critic_obs_size=control.proprioceptive_size + 3, hidden_sizes=(32,))
        policy = ActorCritic(shape)
        teacher = ActorCritic(shape).eval()
        reflection = Go2SagittalReflection(control, policy.log_std) if mirror else None
        config = PPOConfig(epochs=1, minibatch_size=8, entropy_coef=0, value_coef=0)
        learner = PPO(policy, config, reflection=reflection)
        rollout = RolloutBuffer(1, 8, shape)
        observations = torch.randn(8, shape.actor_obs_size)
        observations[::2, :3] = 0
        selected = observations[:, :3].ne(0).any(dim=-1)
        critic = torch.cat((observations, torch.zeros(8, 3)), dim=-1)
        sample = learner.sample(observations, critic)
        # A terminal reward equal to the value estimate isolates the supervised gradient.
        done = torch.ones(8, dtype=torch.bool)
        rollout.add(observations, critic, sample, sample.value, sample.value, done, ~done)
        targets = teacher(observations).detach()
        initial = policy(observations).detach()
        teachers = {}
        moving_targets = initial if teach_standing else targets
        teachers["actor_supervision"] = ActorSupervision(
            moving_targets[None], selected[None], weight=8
        )
        if teach_standing:
            # Only two of the four zero commands have settled. Isolate the second gradient.
            selected = (~selected) & (torch.arange(8) >= 4)
            teachers["standing_reference"] = ActorSupervision(
                targets[None], selected[None], weight=1
            )
        before = torch.nn.functional.mse_loss(initial[selected], targets[selected])
        metrics = learner.update(rollout, **teachers)
        assert metrics["actor_supervision_samples"] == 4
        if teach_standing:
            assert metrics["actor_supervision_mse"] < 1e-12
            assert metrics["standing_reference_samples"] == 2
            assert metrics["standing_reference_mse"] == pytest.approx(before.item())
        else:
            assert metrics["actor_supervision_mse"] == pytest.approx(before.item())
        after = torch.nn.functional.mse_loss(policy(observations)[selected], targets[selected])
        assert after.item() < before.item()


def test_gae_bootstraps_timeouts_but_stops_at_episode_boundaries() -> None:
    rewards = torch.tensor([[1.0], [2.0], [4.0], [8.0]])
    values = torch.tensor([[0.5], [1.0], [2.0], [4.0]])
    next_values = torch.tensor([[1.0], [10.0], [99.0], [5.0]])
    terminated = torch.tensor([[False], [False], [True], [False]])
    truncated = torch.tensor([[False], [True], [False], [False]])
    advantages, returns = generalized_advantage_estimate(
        rewards, values, next_values, terminated, truncated, gamma=0.9, gae_lambda=0.8
    )
    torch.testing.assert_close(advantages[:, 0], torch.tensor([8.6, 10.0, 2.0, 8.5]))
    torch.testing.assert_close(returns[:, 0], torch.tensor([9.1, 11.0, 4.0, 12.5]))


class RotorTracking:
    """A torque-controlled MuJoCo rotor with a continuous velocity command."""

    horizon = 32

    def __init__(self, num_envs: int) -> None:
        self.model = mujoco.MjModel.from_xml_string("""
          <mujoco>
            <option timestep="0.02" gravity="0 0 0"/>
            <worldbody><body>
              <joint name="axis" type="hinge" damping="0.8" armature="0.12"/>
              <geom type="cylinder" size="0.08 0.02" mass="0.3"/>
            </body></worldbody>
            <actuator><motor joint="axis" ctrlrange="-1 1"/></actuator>
          </mujoco>
        """)
        self.data = [mujoco.MjData(self.model) for _ in range(num_envs)]

    def reset(self, targets: np.ndarray) -> None:
        self.targets = targets
        self.step = 0
        for data in self.data:
            mujoco.mj_resetData(self.model, data)

    def observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        velocity = [data.qvel[0] for data in self.data]
        actor_obs = torch.tensor(np.column_stack((velocity, self.targets)), dtype=torch.float32)
        time_remaining = actor_obs.new_full((len(self.data), 1), 1 - self.step / self.horizon)
        return actor_obs, torch.cat((actor_obs, time_remaining), dim=-1)

    def advance(self, actions: torch.Tensor) -> np.ndarray:
        for data, action in zip(self.data, actions[:, 0].numpy(), strict=True):
            data.ctrl[0] = action
            mujoco.mj_step(self.model, data, nstep=4)
        self.step += 1
        return np.asarray([data.qvel[0] for data in self.data]) - self.targets


@torch.inference_mode()
def _tracking_rmse(policy: ActorCritic, task: RotorTracking) -> float:
    task.reset(np.linspace(-0.85, 0.85, len(task.data)))
    errors = []
    for _ in range(task.horizon):
        actor_obs, _ = task.observe()
        errors.append(task.advance(policy(actor_obs)))
    return float(np.sqrt(np.mean(np.square(errors[task.horizon // 2 :]))))


def test_ppo_learns_continuous_velocity_control_in_mujoco() -> None:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(145)
            _train_rotor()
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("freeze_stats", (False, True))
def test_adaptive_actor_update_preserves_rate_and_normalization_settings(freeze_stats) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        task = RotorTracking(4)
        task.reset(np.linspace(-0.8, 0.8, 4))
        shape = PolicyConfig(
            actor_obs_size=2,
            critic_obs_size=3,
            action_size=1,
            hidden_sizes=(8,),
            normalize_observations=True,
        )
        policy = ActorCritic(shape)
        policy.update_observation_stats(*task.observe())
        initial = {k: v.clone() for k, v in policy.actor_normalizer.state_dict().items()}
        config = PPOConfig(
            actor_learning_rate_multiplier=0.25,
            target_kl=1.0,
            minibatch_size=16,
            freeze_actor_normalizer=freeze_stats,
        )
        learner = PPO(policy, config)
        rollout = RolloutBuffer(4, 4, shape)
        done = torch.zeros(4, dtype=torch.bool)
        for _ in range(4):
            actor_obs, critic_obs = task.observe()
            sample = learner.sample(actor_obs, critic_obs)
            reward = 1 - torch.from_numpy(task.advance(sample.action)).float().square()
            with torch.no_grad():
                _, next_critic_obs = task.observe()
                next_value = policy.value(next_critic_obs)
            rollout.add(actor_obs, critic_obs, sample, reward, next_value, done, done)

        metrics = learner.update(rollout)
        if freeze_stats:
            torch.testing.assert_close(policy.actor_normalizer.state_dict(), initial)
        else:
            assert policy.actor_normalizer.count.item() == 20
        assert policy.critic_normalizer.count.item() == 20
        rate_by_parameter = {
            id(parameter): group["lr"]
            for group in learner.optimizer.param_groups
            for parameter in group["params"]
        }
        assert metrics["learning_rate"] == pytest.approx(config.learning_rate * 1.5)
        assert rate_by_parameter[id(policy.log_std)] == metrics["learning_rate"]
        assert all(
            rate_by_parameter[id(p)] == metrics["learning_rate"] for p in policy.critic.parameters()
        )
        assert metrics["actor_learning_rate"] == pytest.approx(metrics["learning_rate"] * 0.25)
        assert all(
            rate_by_parameter[id(p)] == metrics["actor_learning_rate"]
            for p in policy.actor.parameters()
        )


def _train_rotor() -> None:
    rng = np.random.default_rng(145)
    num_envs = 16
    task = RotorTracking(num_envs)
    config = PolicyConfig(
        actor_obs_size=2, critic_obs_size=3, action_size=1, hidden_sizes=(32, 32), initial_std=0.4
    )
    policy = ActorCritic(config)
    ppo = PPO(policy, PPOConfig(minibatch_size=128, entropy_coef=0.002))
    storage = RolloutBuffer(task.horizon, num_envs, config)
    terminated = torch.zeros(num_envs, dtype=torch.bool)

    initial_rmse = _tracking_rmse(policy, task)
    learning_rates = set()
    for _ in range(32):
        task.reset(rng.uniform(-0.95, 0.95, size=num_envs))
        for step in range(task.horizon):
            actor_obs, critic_obs = task.observe()
            sample = ppo.sample(actor_obs, critic_obs)
            error = torch.tensor(task.advance(sample.action), dtype=torch.float32)
            rewards = 1 - error.square() - 0.02 * sample.action[:, 0].square()
            with torch.no_grad():
                _, next_critic_obs = task.observe()
                next_values = policy.value(next_critic_obs)
            storage.add(
                actor_obs,
                critic_obs,
                sample,
                rewards,
                next_values,
                terminated,
                torch.full_like(terminated, step + 1 == task.horizon),
            )
        metrics = ppo.update(storage)
        assert all(np.isfinite(value) for value in metrics.values())
        learning_rates.add(metrics["learning_rate"])
        storage.clear()

    final_rmse = _tracking_rmse(policy, task)
    assert final_rmse < min(0.18, initial_rmse * 0.4), (initial_rmse, final_rmse)
    assert len(learning_rates) > 1
