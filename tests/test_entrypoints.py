from importlib.metadata import distribution

import pytest


@pytest.mark.parametrize(
    "command",
    (
        "go2-mujoco-smoke",
        "go2-mujoco-eval",
        "go2-mujoco-terrain",
        "go2-mujoco-teleop",
        "go2-genesis-train",
    ),
)
def test_installed_command_displays_help(command) -> None:
    (entry,) = distribution("go2-stride").entry_points.select(group="console_scripts", name=command)
    with pytest.raises(SystemExit) as result:
        entry.load()(["--help"])
    assert result.value.code == 0
