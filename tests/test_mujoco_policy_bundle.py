import json
from dataclasses import asdict, replace

import pytest
import torch

from go2_stride.interface import OBSERVATION_SIZE, ControlConfig, ObservationScales
from go2_stride.mujoco import teleop
from go2_stride.mujoco.eval import CommandSegment
from go2_stride.mujoco.eval import main as evaluate
from go2_stride.mujoco.policy import load_mujoco_policy, save_reverse_blend
from go2_stride.mujoco.policy import main as package
from go2_stride.rl.policy import ActorCritic, PolicyConfig, load_policy, save_policy


def constant_policy(mean):
    policy = ActorCritic(PolicyConfig(hidden_sizes=(8,)))
    with torch.no_grad():
        for parameter in policy.actor.parameters():
            parameter.zero_()
        policy.actor[-1].bias.fill_(mean)
    return policy


def test_packed_reverse_blend_preserves_endpoints_and_action_bounds(tmp_path):
    base_path, reverse_path, bundle = [
        tmp_path / name for name in ("base.pt", "reverse.pt", "mix.pt")
    ]
    control = ControlConfig(observation_scales=ObservationScales(command=(2.0, 1.0, 1.0)))
    base, reverse = constant_policy(-2), constant_policy(1)
    save_policy(base_path, base, control)
    save_policy(reverse_path, reverse, control)
    assert package([str(base_path), str(reverse_path), str(bundle)]) == 0
    base_path.unlink()
    reverse_path.unlink()
    policy, recovered = load_mujoco_policy(bundle)
    assert recovered == control
    assert policy.initial_actor_state() is None
    observation = torch.zeros(OBSERVATION_SIZE)
    for vx, weight in ((0.5, 0), (0.0, 0), (-0.15, 0.5), (-0.30, 1), (-1.0, 1)):
        observation[0] = 2 * vx
        mean, state = policy.actor_step(observation, None)
        assert state is None
        torch.testing.assert_close(
            mean.tanh(), base(observation).lerp(reverse(observation), weight)
        )
    with pytest.raises(ValueError, match="cannot initialize"):
        load_policy(bundle)


def test_blend_rejects_mismatched_control(tmp_path):
    base_path, reverse_path, bundle = [
        tmp_path / name for name in ("base.pt", "reverse.pt", "mix.pt")
    ]
    control = ControlConfig()
    save_policy(base_path, constant_policy(0), control)
    save_policy(reverse_path, constant_policy(0), replace(control, action_scale_rad=0.28))
    with pytest.raises(ValueError, match="same Go2 control"):
        save_reverse_blend(bundle, base_path, reverse_path)
    assert not bundle.exists()


def test_forward_speed_bundle_keeps_the_faster_limit_and_smooth_transition(tmp_path):
    base_path, fast_path, bundle = [tmp_path / name for name in ("base.pt", "fast.pt", "mix.pt")]
    control = ControlConfig(observation_scales=ObservationScales(command=(2.0, 1.0, 1.0)))
    fast_control = replace(control, forward_speed_limit_m_s=1.5)
    base, fast = constant_policy(-2), constant_policy(1)
    save_policy(base_path, base, control)
    save_policy(fast_path, fast, fast_control)
    assert package([str(base_path), str(fast_path), str(bundle), "--forward-speed"]) == 0
    policy, recovered = load_mujoco_policy(bundle)
    assert recovered == fast_control
    observation = torch.zeros(OBSERVATION_SIZE)
    for vx, weight in ((-1.0, 0), (0.35, 0), (0.475, 0.5), (0.60, 1), (1.50, 1)):
        observation[0] = 2 * vx
        mean, _ = policy.actor_step(observation, policy.initial_actor_state())
        torch.testing.assert_close(mean.tanh(), base(observation).lerp(fast(observation), weight))


def test_bundle_runs_through_evaluation_and_live_entry(tmp_path, monkeypatch):
    base, reverse, bundle = [tmp_path / name for name in ("base.pt", "reverse.pt", "mix.pt")]
    save_policy(base, constant_policy(0), ControlConfig())
    save_policy(reverse, constant_policy(0.1), ControlConfig())
    save_reverse_blend(bundle, base, reverse)
    schedule = tmp_path / "schedule.json"
    schedule.write_text(json.dumps([asdict(CommandSegment(0.06, -0.30, 0.15, -0.25))]))
    metrics = tmp_path / "metrics.json"
    assert evaluate([str(bundle), "--schedule", str(schedule), "--metrics-out", str(metrics)]) == 0
    assert json.loads(metrics.read_text())["completed_steps"] == 3

    commands = []

    def enter_live(_window, controller, *_args, scene_switch=None):
        assert scene_switch is None
        controller.step([-0.30, 0.15, -0.25])
        commands.append(controller.command.tolist())
        return None

    for name in (
        "init",
        "create_window",
        "make_context_current",
        "swap_interval",
        "set_window_title",
        "destroy_window",
        "terminate",
    ):
        monkeypatch.setattr(teleop.glfw, name, lambda *_args: True)
    monkeypatch.setattr(teleop.glfw, "window_should_close", lambda _window: False)
    monkeypatch.setattr(teleop, "_drive", enter_live)
    assert teleop.main([str(bundle)]) == 0
    assert commands == [[-0.30, 0.15, -0.25]]
