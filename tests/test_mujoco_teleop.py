import json
from io import StringIO
from types import SimpleNamespace

import glfw
import numpy as np
import pytest
import torch

from go2_stride.interface import COMMAND_LIMITS, ControlConfig
from go2_stride.mujoco import teleop
from go2_stride.mujoco.control import MuJoCoPolicy
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.mujoco.teleop import gamepad_command
from go2_stride.rl.policy import ActorCritic, load_policy, save_policy


def test_gamepad_preserves_three_independent_axes_and_center() -> None:
    np.testing.assert_array_equal(gamepad_command(-0.1, 0, 0.08), np.zeros(3))
    np.testing.assert_allclose(gamepad_command(-0.55, -1.0, 0.325), (1.0, 0.25, -0.375))
    np.testing.assert_allclose(gamepad_command(2, -2, -2), np.array(COMMAND_LIMITS) * (1, -1, 1))
    np.testing.assert_allclose(gamepad_command(0, -1, 0, 1.5), (1.5, 0, 0))
    np.testing.assert_allclose(gamepad_command(0, 1, 0, 1.5), (-1, 0, 0))


def test_high_speed_checkpoint_adds_a_forward_only_gear() -> None:
    gear = teleop.ForwardGear.for_control(ControlConfig(forward_speed_limit_m_s=2.8))
    gear.shift(1)
    np.testing.assert_allclose(gamepad_command(0, -1, 0, gear.speed_m_s), (2.8, 0, 0))
    np.testing.assert_allclose(gamepad_command(0, 1, 0, gear.speed_m_s), (-1, 0, 0))


@pytest.mark.parametrize(("tab", "gamepad_y"), ((True, False), (False, True), (True, True)))
def test_drive_records_sampled_controls_with_the_applied_commands(
    monkeypatch, tab, gamepad_y
) -> None:
    def gamepad(*pressed):
        axes = [0.0] * 6
        axes[glfw.GAMEPAD_AXIS_LEFT_X] = -0.55
        axes[glfw.GAMEPAD_AXIS_LEFT_Y] = -1.0
        axes[glfw.GAMEPAD_AXIS_RIGHT_X] = 0.55
        buttons = [glfw.RELEASE] * 15
        for button in pressed:
            buttons[button] = glfw.PRESS
        return SimpleNamespace(axes=axes, buttons=buttons)

    states = [
        gamepad(glfw.GAMEPAD_BUTTON_RIGHT_BUMPER),
        gamepad(),
        gamepad(glfw.GAMEPAD_BUTTON_A, glfw.GAMEPAD_BUTTON_B),
        None,
        gamepad(glfw.GAMEPAD_BUTTON_Y) if gamepad_y else gamepad(),
        gamepad(),
        gamepad(),
    ]
    index = -1

    def poll():
        nonlocal index
        index += 1

    def read_gamepad(slot):
        assert slot == 2
        return states[index] if index >= 0 else None

    controller = SimpleNamespace(
        period_s=0.02,
        sim=SimpleNamespace(scene_path="scene.xml", base_has_external_contact=lambda: False),
    )

    def step(command, *, target_base_height_m):
        controller.command = command.copy()
        return SimpleNamespace(
            sim_time_s=(index + 1) * controller.period_s,
            base_pos_m=np.array([0.0, 0.0, 0.27]),
            base_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            base_linear_vel_world_m_s=np.zeros(3),
            base_angular_vel_rad_s=np.zeros(3),
        )

    controller.step = step
    monkeypatch.setattr(glfw, "poll_events", poll)
    monkeypatch.setattr(glfw, "get_gamepad_state", read_gamepad)

    def read_key(_window, key):
        pressed = (index == 1 and key == glfw.KEY_A) or (index == 4 and key == glfw.KEY_TAB and tab)
        return glfw.PRESS if pressed else glfw.RELEASE

    def clock():
        # The switch poll does not advance physics, so the new scene gets its own first tick.
        tick = index - int(index > 4)
        return max(tick, 0) * 0.02000001

    monkeypatch.setattr(glfw, "get_key", read_key)
    monkeypatch.setattr(glfw, "window_should_close", lambda _window: index == len(states) - 1)
    monkeypatch.setattr(glfw, "set_key_callback", lambda *_args: None)
    monkeypatch.setattr(teleop, "monotonic", clock)
    monkeypatch.setattr(
        teleop,
        "LiveView",
        lambda _controller: SimpleNamespace(draw=lambda *_: None, close=lambda: None),
    )

    trace = StringIO()
    gear = teleop.ForwardGear.for_control(ControlConfig(forward_speed_limit_m_s=2.0))
    window = object()
    switch = teleop._drive(window, controller, gear, "flat", 2, trace, 0, True, 0.16)
    assert switch == {"tab": tab, "gamepad_y": gamepad_y}
    assert (
        teleop._drive(
            window, controller, gear, "ramp", 2, trace, 1, True, 0.16, scene_switch=switch
        )
        is None
    )
    shifted, keyboard, stopped, disconnected, arrived, continued = map(
        json.loads, trace.getvalue().splitlines()
    )
    assert shifted["input"] == {
        "forward_gear": 4,
        "forward_gear_m_s": 2.0,
        "keyboard_direction_active": False,
        "gamepad_slot": 3,
        "gamepad": {
            "left_x": -0.55,
            "left_y": -1.0,
            "right_x": 0.55,
            "a": False,
            "b": False,
            "x": False,
            "y": False,
            "left_bumper": False,
            "right_bumper": True,
        },
    }
    assert shifted["command"] == pytest.approx([2.0, 0.25, -0.75])
    assert keyboard["input"]["keyboard_direction_active"]
    assert keyboard["input"]["gamepad"]["left_y"] == -1.0
    assert keyboard["command"] == [0.0, 0.5, 0.0]
    assert stopped["input"]["gamepad"]["a"] and stopped["input"]["gamepad"]["b"]
    assert stopped["command"] == [0.0] * 3
    assert stopped["target_base_height_m"] == 0.16
    assert disconnected["input"]["gamepad"] is None
    assert disconnected["command"] == [0.0] * 3
    assert disconnected["target_base_height_m"] is None
    assert arrived["scene_index"] == 1
    assert arrived["scene_switch"] == {"tab": tab, "gamepad_y": gamepad_y}
    assert not arrived["input"]["gamepad"]["y"]
    assert "scene_switch" not in disconnected and "scene_switch" not in continued


@pytest.mark.parametrize("speed_limit", (1.0, 1.5))
def test_held_combined_commands_reach_the_actor_after_torso_contact(tmp_path, speed_limit) -> None:
    control = ControlConfig(forward_speed_limit_m_s=speed_limit)
    checkpoint = tmp_path / "standing.pt"
    source = ActorCritic()
    with torch.no_grad():
        for parameter in source.actor.parameters():
            parameter.zero_()
    save_policy(checkpoint, source, control)
    policy, recovered = load_policy(checkpoint)
    sim = Go2MuJoCoSim()
    controller = MuJoCoPolicy(sim, policy, recovered)
    controller.reset(base_pos_m=(0.0, 0.0, 0.04))
    assert sim.base_has_external_contact()

    observations = []

    def capture_input(_network, args):
        observations.append(args[0][:3].cpu().numpy().copy())

    hook = policy.actor.register_forward_pre_hook(capture_input)
    try:
        for _ in range(5):
            telemetry = controller.step(np.array([1.5, -0.7, 1.9]))
            assert telemetry.is_finite
    finally:
        hook.remove()

    limits = (speed_limit, -0.5, 1.5)
    np.testing.assert_allclose(observations, np.tile(limits, (5, 1)))
    np.testing.assert_allclose(controller.command, limits)
    assert telemetry.sim_time_s >= 0.1 - 1e-9
