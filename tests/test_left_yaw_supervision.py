import torch

from go2_stride.genesis.left_yaw_supervision import LeftYawSupervision
from go2_stride.interface import OBSERVATION_SIZE, ControlConfig
from go2_stride.rl.policy import ActorCritic, PolicyConfig


def test_left_yaw_supervision_selects_flat_pure_left_and_freezes_the_source():
    source = ActorCritic(PolicyConfig(hidden_sizes=(8,)))
    supervisor = LeftYawSupervision(source, ControlConfig(), weight=0.5)
    obs = torch.arange(6 * OBSERVATION_SIZE, dtype=torch.float32).reshape(2, 3, -1) / 100
    commands = torch.tensor(
        [
            [[0, 0, 0.4], [0, 0, -0.4], [0, 0, 0.4]],
            [[0.1, 0, 0.4], [0, 0, 0.2], [0, 0, 0]],
        ]
    )
    flat = torch.tensor([True, True, False])
    before = supervisor.targets(obs, commands, flat)
    assert before.selected.tolist() == [[True, False, False], [False, False, False]]
    assert torch.count_nonzero(before.actions[~before.selected]) == 0
    assert not before.actions.requires_grad

    with torch.no_grad():
        for parameter in source.parameters():
            parameter.zero_()
    after = supervisor.targets(obs, commands, flat)
    torch.testing.assert_close(after.actions, before.actions, rtol=0, atol=0)
