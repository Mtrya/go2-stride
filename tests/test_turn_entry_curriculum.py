import pytest
import torch

from go2_stride.genesis.turn_entry import TurnEntryCurriculum


@pytest.mark.parametrize(
    ("order", "segments"),
    [
        ("stop-last", ((0, 150), (150, 200))),
        ("forward-last", ((50, 200), (0, 50))),
    ],
)
def test_turn_entry_schedule_reorders_only_the_prelude_in_reserved_lanes(order, segments):
    flat = torch.tensor([1, 2, 4])
    curriculum = TurnEntryCurriculum(flat, 2, order, 0.02, 600)
    commands = torch.full((5, 3), 0.17)
    recorded = []
    for tick in range(601):
        ticks = torch.full((5,), tick, dtype=torch.long)
        curriculum.apply(commands, ticks)
        recorded.append(commands.clone())
    result = torch.stack(recorded)
    walk, stop = segments
    torch.testing.assert_close(result[walk[0] : walk[1], 1:3, 0], torch.full((150, 2), 0.50))
    assert not result[stop[0] : stop[1], 1:3].any()
    expected_turns = torch.tensor([[0, 0, 0.4], [0, 0, -0.4]]).expand(300, 2, 3)
    torch.testing.assert_close(result[200:500, 1:3], expected_turns)
    assert not result[500:, 1:3].any()
    torch.testing.assert_close(result[:, [0, 3, 4]], torch.full((601, 3, 3), 0.17))


def test_turn_entry_records_actual_transition_and_aborted_prelude():
    curriculum = TurnEntryCurriculum(torch.arange(4), 4, "forward-last", 0.02, 600)
    ticks = torch.tensor([200, 201, 200, 30])
    velocity = torch.tensor([[0.5, 0, 0], [0.4, 0, 0], [0.05, 0, 0], [0.1, 0, 0]])
    feet = torch.tensor(
        [
            [True, False, False, True],
            [True, True, True, True],
            [False, True, True, False],
            [False, False, False, False],
        ],
    )
    curriculum.record(ticks, velocity, feet, torch.tensor([False, False, False, True]))
    stats = curriculum.metrics()
    assert stats["left"]["command_steps"] == {
        "prelude_forward": 1,
        "prelude_stop": 0,
        "pure_turn": 1,
        "final_stop": 0,
    }
    assert stats["right"]["command_steps"] == {
        "prelude_forward": 1,
        "prelude_stop": 1,
        "pure_turn": 0,
        "final_stop": 0,
    }
    assert stats["left"]["entry_count"] == stats["right"]["entry_count"] == 1
    assert stats["left"]["entry_mean_planar_speed_m_s"] == pytest.approx(0.50)
    assert stats["right"]["entry_mean_planar_speed_m_s"] == pytest.approx(0.05)
    assert stats["left"]["moving_entries"] == stats["right"]["settled_entries"] == 1
    assert stats["left"]["entry_contact_masks"][9] == stats["right"]["entry_contact_masks"][6] == 1
    assert stats["right"]["early_terminations"] == 1
