"""Write a side view of the Go2 rollout using MuJoCo and FFmpeg."""

from contextlib import ExitStack
from os import name as os_name
from pathlib import Path
from subprocess import PIPE, Popen
from tempfile import TemporaryDirectory

import mujoco
import numpy as np


class FollowVideo:
    def __init__(self, path: Path, model: mujoco.MjModel, frame_period_s: float) -> None:
        self.path = path
        self.model = model
        self.frame_period_s = frame_period_s
        self.width = 960
        self.height = 540
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth = 115
        self.camera.elevation = -16
        self.camera.distance = 1.25

    def __enter__(self) -> "FollowVideo":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raise FileExistsError(self.path)
        self.model.vis.global_.offwidth = self.width
        self.model.vis.global_.offheight = self.height
        with ExitStack() as resources:
            staging = resources.enter_context(
                TemporaryDirectory(prefix=".recording-", dir=self.path.parent)
            )
            self._staged_path = Path(staging) / self.path.name
            self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
            resources.callback(self.renderer.close)
            self.encoder = Popen(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-n",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{self.width}x{self.height}",
                    "-framerate",
                    f"{1 / self.frame_period_s:g}",
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(self._staged_path),
                ],
                stdin=PIPE,
            )
            self._resources = resources.pop_all()
        self._wrote_frame = False
        return self

    def write(self, data: mujoco.MjData, base_pos_m: np.ndarray) -> None:
        self.camera.lookat[:] = base_pos_m
        self.camera.lookat[2] = max(0.12, self.camera.lookat[2] - 0.07)
        mujoco.mj_kinematics(self.model, data)
        self.renderer.update_scene(data, camera=self.camera)
        self.encoder.stdin.write(self.renderer.render().tobytes())
        self._wrote_frame = True

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        with self._resources:
            try:
                self.encoder.stdin.close()
            except BrokenPipeError:
                if exc_type is None:
                    raise
            finally:
                status = self.encoder.wait()
            if exc_type is not None:
                return
            if status:
                raise RuntimeError(f"FFmpeg exited with status {status} while writing {self.path}")
            if not self._wrote_frame:
                return
            # Windows rename refuses to replace a destination, while POSIX rename overwrites it.
            if os_name == "nt":
                self._staged_path.rename(self.path)
            else:
                self.path.hardlink_to(self._staged_path)
