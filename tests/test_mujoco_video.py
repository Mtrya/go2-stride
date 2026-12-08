"""Verify that only complete FFmpeg recordings use the requested filename."""

import shutil
from subprocess import run
from types import SimpleNamespace

import numpy as np
import pytest

from go2_stride.mujoco import video


@pytest.fixture
def recorder(monkeypatch):
    if shutil.which("ffmpeg") is None:
        pytest.skip("FFmpeg is required to test MP4 publication")

    def renderer(_model, *, height, width):
        frame = np.full((height, width, 3), 96, dtype=np.uint8)
        return SimpleNamespace(
            update_scene=lambda *args, **kwargs: None,
            render=lambda: frame,
            close=lambda: None,
        )

    monkeypatch.setattr(video.mujoco, "MjvCamera", lambda: SimpleNamespace(lookat=np.zeros(3)))
    monkeypatch.setattr(video.mujoco, "mj_kinematics", lambda *_args: None)
    monkeypatch.setattr(video.mujoco, "Renderer", renderer)
    model = SimpleNamespace(vis=SimpleNamespace(global_=SimpleNamespace()))

    def create(output):
        clip = video.FollowVideo(output, model, 0.02)
        clip.width, clip.height = 64, 48
        return clip

    return create


def test_successful_recording_appears_after_close_and_decodes(tmp_path, recorder):
    output = tmp_path / "rollout.mp4"
    with recorder(output) as clip:
        for _ in range(5):
            clip.write(None, np.zeros(3))
        assert not output.exists()

    decode = run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(output),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
    )
    assert len(decode.stdout) == 5 * 64 * 48 * 3
    assert list(tmp_path.iterdir()) == [output]


def test_interrupted_encoder_leaves_no_final_file(tmp_path, recorder):
    output = tmp_path / "rollout.mp4"
    with pytest.raises((BrokenPipeError, RuntimeError)):
        with recorder(output) as clip:
            for _ in range(10):
                clip.write(None, np.zeros(3))
            clip.encoder.kill()
            clip.encoder.wait()
    assert not list(tmp_path.iterdir())


def test_failed_rollout_discards_encodable_frames(tmp_path, recorder):
    output = tmp_path / "rollout.mp4"
    with pytest.raises(ValueError, match="simulation stopped"):
        with recorder(output) as clip:
            clip.write(None, np.zeros(3))
            raise ValueError("simulation stopped")
    assert not list(tmp_path.iterdir())


def test_overlapping_recording_keeps_the_first_published_file(tmp_path, recorder):
    output = tmp_path / "rollout.mp4"
    with pytest.raises(FileExistsError):
        with recorder(output) as slow:
            slow.write(None, np.zeros(3))
            with recorder(output) as fast:
                fast.write(None, np.zeros(3))
                fast.write(None, np.zeros(3))
            first_recording = output.read_bytes()
    assert output.read_bytes() == first_recording
    assert list(tmp_path.iterdir()) == [output]
