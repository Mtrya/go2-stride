import math

import numpy as np
import pytest
import torch

from go2_stride.genesis.continuation import build_model_settings
from go2_stride.interface import OBSERVATION_SIZE, ControlConfig
from go2_stride.mujoco.eval import CommandSegment, evaluate_checkpoint_in_mujoco
from go2_stride.mujoco.height_sensor import MuJoCoHeightSensor
from go2_stride.mujoco.sim import Go2MuJoCoSim
from go2_stride.mujoco.terrain import KINDS, generate_terrain
from go2_stride.perception import height_grid_probes, scale_height_contrast
from go2_stride.rl.policy import ActorCritic, PolicyConfig, load_policy, save_policy


@pytest.mark.parametrize(
    ("scale", "encoder_sizes", "actor_history", "history_size"),
    (
        (1.0, (), "none", 0),
        (4.0, (), "none", 0),
        (1.0, (8, 4), "none", 0),
        (1.0, (8, 4), "gru", 16),
    ),
)
def test_forward_height_checkpoint_uses_the_same_observations_in_evaluation(
    tmp_path, scale, encoder_sizes, actor_history, history_size
) -> None:
    offsets = ((0.25, 0.0), (0.43, 0.0), (0.68, 0.0))
    config = PolicyConfig(
        actor_obs_size=OBSERVATION_SIZE + len(offsets),
        forward_height_probes_m=offsets,
        forward_height_contrast_scale=scale,
        forward_height_encoder_sizes=encoder_sizes,
        actor_history=actor_history,
        history_size=history_size,
    )
    control = ControlConfig()
    scene = generate_terrain(tmp_path / "stairs", "stairs")
    sim = Go2MuJoCoSim(scene)
    pose = sim.reset_to_standing(base_pos_m=(0.30, 0.0, 0.30))
    sensor = MuJoCoHeightSensor(sim, offsets)
    np.testing.assert_allclose(sensor.measure(pose), [0.30, 0.255, 0.21], atol=1e-6)

    checkpoint = tmp_path / "forward-height.pt"
    save_policy(checkpoint, ActorCritic(config), control)
    loaded, _ = load_policy(checkpoint)
    assert loaded.config.forward_height_probes_m == offsets
    assert loaded.config.forward_height_contrast_scale == scale
    assert loaded.config.forward_height_encoder_sizes == encoder_sizes
    summary, _ = evaluate_checkpoint_in_mujoco(
        checkpoint,
        schedule=(CommandSegment(0.08, 0.15, 0.0, 0.0),),
        scene_path=scene,
    )
    assert summary.finite and summary.completed_steps == 4


@pytest.mark.parametrize(("actor_history", "history_size"), (("none", 0), ("gru", 16)))
def test_forward_encoder_actions_and_gradients_use_the_height_scan(
    tmp_path, actor_history, history_size
) -> None:
    offsets = ((0.25, 0.0), (0.43, 0.0), (0.68, 0.0))
    model = build_model_settings(
        {"policy": {"forward_height_probes_m": offsets, "forward_height_encoder_sizes": [8, 4]}},
        actor_history=actor_history,
        history_size=history_size,
    )
    scans = []
    for kind in ("flat", "stairs"):
        scene = generate_terrain(tmp_path / kind, kind)
        sim = Go2MuJoCoSim(scene)
        pose = sim.reset_to_standing(base_pos_m=(0.30, 0.0, 0.30))
        scans.append(MuJoCoHeightSensor(sim, offsets).measure(pose))
    height_observations = torch.tensor(np.stack(scans), dtype=torch.float32)
    observations = torch.cat((torch.zeros(2, OBSERVATION_SIZE), height_observations), dim=-1)

    with torch.random.fork_rng():
        torch.manual_seed(7)
        policy = ActorCritic(model.policy_config)
    if actor_history == "gru":
        initial = policy.initial_actor_state((2,))
        done = torch.zeros((2, 2), dtype=torch.bool)
        # Both actors see the same frame after the first scan. Only state can carry the difference.
        frames = torch.stack((observations, observations[:1].expand_as(observations)))
        action = policy.sequence_distribution(frames, initial, done).mean[-1].tanh()
    else:
        action = policy(observations)
    assert (action[0] - action[1]).abs().max() > 1e-6
    (action[0] - action[1]).square().sum().backward()
    assert all(
        tensor.grad is not None and torch.count_nonzero(tensor.grad)
        for tensor in policy.actor.height_encoder.parameters()
    )


@pytest.mark.parametrize(("scale", "dense"), ((1.0, False), (4.0, False), (1.0, True)))
def test_genesis_and_mujoco_agree_on_forward_probes_at_the_same_rolled_pose(
    tmp_path, scale, dense
) -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    offsets = (
        height_grid_probes(
            tuple(i / 10 for i in range(-4, 12)), tuple(i / 100 for i in range(-45, 46, 10))
        )
        if dense
        else tuple((x, y) for x in (0.25, 0.55, 0.70) for y in (-0.18, 0.0, 0.18))
    )
    local_position = (0.30, 0.08, 0.31)
    yaw_half, roll_half = 0.31, 0.12
    cy, sy = math.cos(yaw_half), math.sin(yaw_half)
    cr, sr = math.cos(roll_half), math.sin(roll_half)
    quat = (cy * cr, cy * sr, sy * sr, sy * cr)
    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        environment = Go2VelocityTracking(
            len(KINDS),
            ControlConfig(),
            VelocityTrackingConfig(),
            TerrainCurriculumConfig(),
            forward_height_probes_m=offsets,
            forward_height_contrast_scale=scale,
        )
        terrain = environment.terrain
        qpos = environment.robot.get_qpos().clone()
        base = environment.robot.get_link("base").joints[0].qs_idx_local
        qpos[:, base] = torch.tensor((*local_position, *quat))
        qpos[:, base[1]] += terrain.origin_y()
        environment.robot.set_qpos(qpos, zero_velocity=True)
        environment.state = environment._read_state()
        actor_obs, _ = environment.observations()

        stairs = next(course for course in terrain.courses if course["terrain"] == "stairs")
        scenes = {
            "flat": generate_terrain(tmp_path / "flat", "flat"),
            "stairs": generate_terrain(
                tmp_path / "stairs", "stairs", parameter_overrides=stairs["parameters"]
            ),
        }
        for kind, scene in scenes.items():
            sim = Go2MuJoCoSim(scene)
            pose = sim.reset_to_standing(base_pos_m=local_position, base_quat_wxyz=quat)
            values = MuJoCoHeightSensor(sim, offsets).measure(pose)
            encoded = scale_height_contrast(values, scale)
            genesis_values = actor_obs[KINDS.index(kind), OBSERVATION_SIZE:].numpy()
            np.testing.assert_allclose(encoded, genesis_values, atol=2e-6)
            np.testing.assert_allclose(encoded.mean(), values.mean(), atol=1e-9)
            np.testing.assert_allclose(np.ptp(encoded), scale * np.ptp(values), atol=1e-9)
            if kind == "stairs":
                assert values.min() < values.max()
    finally:
        gs.destroy()


def test_dense_cnn_checkpoint_runs_500_finite_mujoco_steps(tmp_path):
    model = build_model_settings(
        {
            "policy": {
                "forward_height_grid_m": {
                    "x": [i / 10 for i in range(-4, 12)],
                    "y": [i / 100 for i in range(-45, 46, 10)],
                },
                "forward_height_encoder": "cnn",
                "forward_height_encoder_sizes": [8, 16, 24],
            }
        }
    )
    policy = ActorCritic(model.policy_config)
    # The smoke test exercises sensor and inference plumbing without a trained policy.
    torch.nn.init.zeros_(policy.actor.network[-1].weight)
    torch.nn.init.zeros_(policy.actor.network[-1].bias)
    checkpoint = tmp_path / "dense-cnn.pt"
    save_policy(checkpoint, policy, model.control)
    scene = generate_terrain(tmp_path / "stairs", "stairs")
    summary, _ = evaluate_checkpoint_in_mujoco(
        checkpoint,
        schedule=(CommandSegment(500 * model.control.period_s, 0.20, 0.0, 0.0),),
        scene_path=scene,
        stop_on_fall=False,
    )
    assert summary.finite and summary.completed_steps == 500


def test_rough_course_probe_rays_match_genesis(tmp_path) -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig
    from go2_stride.mujoco.terrain import ROUGH_KINDS

    offsets = tuple((x, y) for x in (0.22, 0.33, 0.54) for y in (-0.19, 0.0, 0.19))
    local_position = (0.77, 0.17, 0.33)
    quat = (math.cos(0.2), 0.0, 0.0, math.sin(0.2))
    control = ControlConfig(base_height_range_m=(0.16, 0.30))
    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            len(KINDS),
            control,
            VelocityTrackingConfig(command_hold_s=control.period_s),
            TerrainCurriculumConfig(
                course_split="rough-development",
                ramp_angles_deg=(8.0,),
                stair_rises_m=(0.12,),
                obstacle_heights_m=(0.13,),
                rough_heights_m=(0.12,),
                obstacle_layouts_per_level=2,
            ),
            forward_height_probes_m=offsets,
        )
        qpos = env.robot.get_qpos().clone()
        base = env.robot.get_link("base").joints[0].qs_idx_local
        qpos[:, base] = torch.tensor((*local_position, *quat))
        qpos[:, base[1]] += env.terrain.origin_y()
        env.robot.set_qpos(qpos, zero_velocity=True)
        env.state = env._read_state()
        actor_obs, _ = env.observations()
        for kind in ROUGH_KINDS:
            course = next(row for row in env.terrain.courses if row["terrain"] == kind)
            scene = generate_terrain(
                tmp_path / kind,
                kind,
                "rough-development",
                seed=course["seed"],
                parameter_overrides=course["parameters"],
            )
            sim = Go2MuJoCoSim(scene)
            pose = sim.reset_to_standing(base_pos_m=local_position, base_quat_wxyz=quat)
            heights = MuJoCoHeightSensor(sim, offsets).measure(pose)
            assert np.ptp(heights) >= 0.025
            np.testing.assert_allclose(
                heights,
                actor_obs[KINDS.index(kind), control.proprioceptive_size :].numpy(),
                atol=5e-6,
            )
        transition = env.step(torch.zeros(len(KINDS), 12))
        assert torch.isfinite(transition.reward).all()
        assert not (transition.terminated | transition.truncated).any()
        _, next_critic = env.observations()
        torch.testing.assert_close(
            transition.next_critic_obs[:, : control.proprioceptive_size],
            next_critic[:, : control.proprioceptive_size],
        )
    finally:
        gs.destroy()
