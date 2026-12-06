"""Drive a Go2 checkpoint in a live MuJoCo viewer with a gamepad or keyboard."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from time import monotonic, sleep
from typing import TextIO

import glfw
import mujoco
import numpy as np

from go2_stride.interface import COMMAND_LIMITS
from go2_stride.mujoco.control import MuJoCoPolicy, body_velocity, gravity_z
from go2_stride.mujoco.policy import load_mujoco_policy
from go2_stride.mujoco.sim import Go2MuJoCoSim


def gamepad_command(left_x: float, left_y: float, right_x: float) -> np.ndarray:
    """Map Xbox-style stick input to forward, left, and counterclockwise velocities."""
    axes = np.clip(np.array((-left_y, -left_x, -right_x)), -1.0, 1.0)
    deadzone = 0.10
    scaled = np.maximum(np.abs(axes) - deadzone, 0) / (1 - deadzone)
    return np.asarray(COMMAND_LIMITS) * np.sign(axes) * scaled


def _keyboard_command(window) -> tuple[np.ndarray, bool]:
    direction_keys = (glfw.KEY_W, glfw.KEY_S, glfw.KEY_A, glfw.KEY_D, glfw.KEY_Q, glfw.KEY_E)
    pressed = tuple(
        int(glfw.get_key(window, key) == glfw.PRESS) for key in direction_keys
    )
    forward, back, left, right, turn_left, turn_right = pressed
    axes = np.array((forward - back, left - right, turn_left - turn_right))
    precision = any(
        glfw.get_key(window, key) == glfw.PRESS
        for key in (glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT)
    )
    return axes * np.asarray(COMMAND_LIMITS) * (0.35 if precision else 1.0), any(pressed)


class LiveView:
    def __init__(self, controller: MuJoCoPolicy) -> None:
        self.sim = controller.sim
        self.scene = mujoco.MjvScene(self.sim.model, maxgeom=2000)
        self.context = mujoco.MjrContext(self.sim.model, mujoco.mjtFontScale.mjFONTSCALE_100)
        self.camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.camera)
        self.camera.azimuth = 120
        self.camera.elevation = -19
        self.camera.distance = 1.65
        self.options = mujoco.MjvOption()

    def draw(self, window, base_position: np.ndarray) -> None:
        width, height = glfw.get_framebuffer_size(window)
        if width < 1 or height < 1:
            return
        self.camera.lookat[:] = base_position
        self.camera.lookat[2] -= 0.05
        mujoco.mj_kinematics(self.sim.model, self.sim.data)
        mujoco.mjv_updateScene(
            self.sim.model,
            self.sim.data,
            self.options,
            None,
            self.camera,
            mujoco.mjtCatBit.mjCAT_ALL,
            self.scene,
        )
        mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), self.scene, self.context)
        glfw.swap_buffers(window)

    def close(self) -> None:
        self.context.free()


def _switch_pressed(window, pad) -> bool:
    return glfw.get_key(window, glfw.KEY_TAB) == glfw.PRESS or (
        pad is not None and pad.buttons[glfw.GAMEPAD_BUTTON_Y] == glfw.PRESS
    )


def _drive(
    window,
    controller: MuJoCoPolicy,
    scene_name: str,
    joystick: int,
    trace: TextIO | None,
    scene_index: int,
    more_scenes: bool,
) -> bool:
    """Run one scene; return true when the operator asks to switch terrain."""
    view = LiveView(controller)
    next_tick = next_status = next_draw = monotonic()
    previous_reset = False
    previous_switch = _switch_pressed(window, glfw.get_gamepad_state(joystick))
    reset_count = 0
    fell = False
    try:
        while not glfw.window_should_close(window):
            glfw.poll_events()
            if glfw.get_key(window, glfw.KEY_ESCAPE) == glfw.PRESS:
                return False
            pad = glfw.get_gamepad_state(joystick)
            reset = glfw.get_key(window, glfw.KEY_R) == glfw.PRESS
            switch = _switch_pressed(window, pad)
            stop = glfw.get_key(window, glfw.KEY_SPACE) == glfw.PRESS
            command, keyboard_active = _keyboard_command(window)
            if pad is not None:
                stop |= pad.buttons[glfw.GAMEPAD_BUTTON_A] == glfw.PRESS
                reset |= pad.buttons[glfw.GAMEPAD_BUTTON_X] == glfw.PRESS
                if not keyboard_active:
                    axes = pad.axes
                    command = gamepad_command(
                        axes[glfw.GAMEPAD_AXIS_LEFT_X],
                        axes[glfw.GAMEPAD_AXIS_LEFT_Y],
                        axes[glfw.GAMEPAD_AXIS_RIGHT_X],
                    )
            if switch and not previous_switch and more_scenes:
                return True
            if reset and not previous_reset:
                controller.reset()
                reset_count += 1
                fell = False
                next_status = monotonic()
            previous_reset, previous_switch = reset, switch
            if stop or reset:
                command.fill(0)
            now = monotonic()
            if now < next_tick:
                sleep(next_tick - now)
                continue
            # Catch up after a slow redraw while limiting a burst after window stalls.
            next_tick = max(next_tick, now - 0.25)
            while next_tick <= now:
                telemetry = controller.step(command)
                measured = body_velocity(telemetry)
                fell = (
                    fell
                    or gravity_z(telemetry) > -0.5
                    or controller.sim.base_has_external_contact()
                )
                if trace is not None:
                    trace.write(
                        json.dumps(
                            {
                                "scene_index": scene_index,
                                "scene": str(controller.sim.scene_path),
                                "reset": reset_count,
                                "sim_time_s": telemetry.sim_time_s,
                                "command": controller.command.tolist(),
                                "measured": measured.tolist(),
                                "base_pos_m": telemetry.base_pos_m.tolist(),
                                "fell": fell,
                            }
                        )
                        + "\n"
                    )
                next_tick += controller.period_s
            if now >= next_status:
                cmd_text = ", ".join(f"{value:+.2f}" for value in controller.command)
                measured_text = ", ".join(f"{value:+.2f}" for value in measured)
                status = "fallen" if fell else "upright"
                print(
                    f"{scene_name} | cmd ({cmd_text}) | measured ({measured_text}) | "
                    f"{status} | resets {reset_count}",
                    flush=True,
                )
                next_status = now + 0.5
            if now >= next_draw:
                view.draw(window, telemetry.base_pos_m)
                next_draw = now + 1 / 30
    finally:
        view.close()
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Saved Go2 policy checkpoint")
    scenes = parser.add_mutually_exclusive_group()
    scenes.add_argument("--scene", type=Path, help="Custom MuJoCo scene")
    scenes.add_argument(
        "--terrain-dir",
        action="append",
        type=Path,
        help="A generated terrain directory; repeat to enable switching",
    )
    parser.add_argument(
        "--gamepad", type=int, choices=range(1, 17), default=1, help="GLFW gamepad slot, 1–16"
    )
    parser.add_argument(
        "--trace-out",
        type=Path,
        help="Write the command and measured state of each tick as JSON Lines",
    )
    args = parser.parse_args(argv)
    policy, control = load_mujoco_policy(args.checkpoint)
    if args.terrain_dir:
        paths = [directory / "scene.xml" for directory in args.terrain_dir]
        names = [directory.name for directory in args.terrain_dir]
    else:
        paths = [args.scene]
        names = [args.scene.name if args.scene else "Go2 flat ground"]

    if not glfw.init():
        parser.error("Could not initialize GLFW. Run the live viewer in a desktop session.")
    window = None
    try:
        window = glfw.create_window(1000, 620, "Go2 Stride", None, None)
        if window is None:
            parser.error("Could not create the Go2 viewer window.")
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        recording = nullcontext()
        if args.trace_out is not None:
            args.trace_out.parent.mkdir(parents=True, exist_ok=True)
            recording = args.trace_out.open("x", buffering=1)
        with recording as trace:
            index = 0
            while not glfw.window_should_close(window):
                glfw.set_window_title(window, f"Go2 Stride | {names[index]}")
                controller = MuJoCoPolicy(Go2MuJoCoSim(paths[index]), policy, control)
                if not _drive(
                    window, controller, names[index], args.gamepad - 1, trace, index, len(paths) > 1
                ):
                    break
                index = (index + 1) % len(paths)
    except FloatingPointError as error:
        parser.exit(1, f"{error}\n")
    finally:
        if window is not None:
            glfw.destroy_window(window)
        glfw.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
