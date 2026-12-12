import json

import mujoco
import numpy as np
import pytest
import torch

from go2_stride.interface import ACTION_SIZE, OBSERVATION_SIZE, ControlConfig
from go2_stride.mujoco.terrain import STANDARD_KINDS as KINDS
from go2_stride.mujoco.terrain import (
    TERRAIN_SETS,
    TerrainParameters,
    descending_course,
    generate_terrain,
    stair_round_trip_course,
    terrain_course,
)


@pytest.mark.parametrize("kind", ("ramp", "stairs"))
def test_descending_course_reuses_the_uphill_geometry_from_the_high_side(kind):
    params, seed = TERRAIN_SETS["rough-development"]
    uphill, _ = terrain_course(kind, params, seed)
    downhill, finish, spawn_surface = descending_course(kind, params, seed)
    assert len(uphill) == len(downhill)
    for original, reflected in zip(uphill, downhill, strict=True):
        assert reflected.name == original.name
        assert reflected.half_size_m == original.half_size_m
        assert reflected.pitch_rad == -original.pitch_rad
    platform = downhill[-1]
    assert platform.center_m[0] - platform.half_size_m[0] < 0
    assert platform.center_m[0] + platform.half_size_m[0] == pytest.approx(params.start_x_m)
    assert platform.center_m[2] + platform.half_size_m[2] == pytest.approx(spawn_surface)
    assert spawn_surface > 0
    assert finish > max(box.center_m[0] + box.half_size_m[0] for box in downhill)


def test_maneuver_kinds_optionally_include_stairs() -> None:
    pytest.importorskip("genesis")
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    assert TerrainCurriculumConfig().maneuver_kinds() == ("ramp", "rough", "rubble")
    assert TerrainCurriculumConfig(maneuver_stairs=True).maneuver_kinds() == (
        "ramp",
        "rough",
        "rubble",
        "stairs",
    )


@pytest.mark.parametrize("enable", (False, True))
def test_obstacle_maneuver_stops_and_resumes_when_enabled(enable):
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig
    from go2_stride.genesis.terrain_commands import maneuver_step_counts

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            len(KINDS),
            ControlConfig(),
            VelocityTrackingConfig(),
            TerrainCurriculumConfig(maneuver_fraction=1.0, maneuver_obstacles=enable),
        )
        obstacle = env.terrain.kind == KINDS.index("obstacles")
        forward = env.terrain.crossing_commands[obstacle]
        torch.testing.assert_close(env.commands[obstacle], forward)
        x, _, z = env.robot.get_link("base").joints[0].qs_idx_local[:3]
        qpos = env.robot.get_qpos().clone()
        qpos[obstacle, x] = env.terrain.start_x_m + 0.2
        qpos[obstacle, z] += 0.15
        env.robot.set_qpos(qpos, zero_velocity=True)

        action = torch.zeros(env.num_envs, ACTION_SIZE, device=env.device)
        result = env.step(action)
        assert not result.terminated[obstacle].any()
        counts = maneuver_step_counts(env.terrain_maneuver_phase, env.terrain.kind, KINDS)
        assert counts["obstacles"]["stop"] == int(enable)
        torch.testing.assert_close(
            env.commands[obstacle], torch.zeros_like(forward) if enable else forward
        )

        elapsed = env._terrain_maneuvers.stop_steps + 2 * env._terrain_maneuvers.turn_steps
        env.episode_steps[obstacle] += elapsed
        env.step(action)
        counts = maneuver_step_counts(env.terrain_maneuver_phase, env.terrain.kind, KINDS)
        assert counts["obstacles"]["resumed"] == int(enable)
        torch.testing.assert_close(env.commands[obstacle], forward)
    finally:
        gs.destroy()


def test_obstacle_maneuver_waits_for_its_offset_and_reports_onset_support():
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            len(KINDS),
            ControlConfig(),
            VelocityTrackingConfig(),
            TerrainCurriculumConfig(
                maneuver_fraction=1.0, maneuver_obstacles=True, obstacle_maneuver_offsets_m=(0.55,)
            ),
        )
        obstacle = env.terrain.kind == KINDS.index("obstacles")
        forward = env.terrain.crossing_commands[obstacle]
        x, _, z = env.robot.get_link("base").joints[0].qs_idx_local[:3]
        qpos = env.robot.get_qpos().clone()
        qpos[obstacle, z] += 0.20
        qpos[obstacle, x] = env.terrain.start_x_m + 0.20
        env.robot.set_qpos(qpos, zero_velocity=True)
        action = torch.zeros(env.num_envs, ACTION_SIZE, device=env.device)
        before = env.step(action)
        torch.testing.assert_close(env.commands[obstacle], forward)
        assert before.obstacle_stop_onsets.isnan().all()

        qpos[obstacle, x] = env.terrain.start_x_m + 0.60
        env.robot.set_qpos(qpos, zero_velocity=True)
        onset = env.step(action)
        torch.testing.assert_close(env.commands[obstacle], torch.zeros_like(forward))
        x_at_stop, support = onset.obstacle_stop_onsets[obstacle][0].tolist()
        assert x_at_stop == pytest.approx(env.terrain.start_x_m + 0.60, abs=0.03)
        assert support == 0
        assert onset.obstacle_stop_onsets[~obstacle].isnan().all()
        assert env.step(action).obstacle_stop_onsets.isnan().all()
    finally:
        gs.destroy()


def test_descending_ramp_and_stair_resets_and_route_gates() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        count = len(KINDS) * 2
        control = ControlConfig(standing_height_target_m=0.315, standing_spawn_height_m=0.34)
        env = Go2VelocityTracking(
            count, control, VelocityTrackingConfig(), TerrainCurriculumConfig(downhill_fraction=0.5)
        )
        terrain = env.terrain
        positions = env.robot.get_pos().clone()
        assert terrain.downhill.sum().item() == 2
        for kind in ("ramp", "stairs"):
            indices = (terrain.kind == KINDS.index(kind)).nonzero(as_tuple=True)[0]
            down = indices[terrain.downhill[indices]].item()
            up = indices[~terrain.downhill[indices]].item()
            course = next(
                course
                for course in terrain.courses
                if course["terrain"] == kind
                and course["level"] == 0
                and course.get("direction") == "downhill"
            )
            _, finish, start = descending_course(
                kind, TerrainParameters(**course["parameters"]), course["seed"]
            )
            assert positions[down, 2].item() == pytest.approx(0.34 + start)
            assert positions[up, 2].item() == pytest.approx(0.34)
            assert terrain.crossing_commands[down, 0].item() > 0
            probes = torch.stack((positions[down, :2], positions[down, :2]))
            probes[1, 0] = finish
            heights = terrain.height_at(probes[None], env_indices=torch.tensor([down]))
            torch.testing.assert_close(heights, torch.tensor([[start, 0.0]]))
            positions[down, 0] = finish + 0.01
        crossed, outside = terrain.route_status(positions)
        assert crossed.tolist() == terrain.downhill.tolist()
        assert not outside.any()

        stairs = KINDS.index("stairs")
        uphill = (terrain.kind == stairs) & ~terrain.downhill
        downhill = (terrain.kind == stairs) & terrain.downhill
        terrain.advance(crossed | uphill, crossed, outside)
        assert terrain.level[downhill].item() == 1
        positions[uphill, 0] = terrain.finish_x_m()[uphill] + 0.01
        positions[downhill, 1] = terrain.origin_y()[downhill] + 2.0
        crossed, outside = terrain.route_status(positions)
        terrain.advance(crossed | outside, crossed, outside)
        metrics = terrain.metrics()
        assert metrics["stair_direction"] == {
            "uphill": {"environments": 1, "crossings": [1, 0, 0], "failures": [1, 0, 0]},
            "downhill": {"environments": 1, "crossings": [1, 0, 0], "failures": [0, 1, 0]},
        }
        assert metrics["level_counts"][stairs] == [1, 1, 0]
        assert metrics["crossings"][stairs] == [2, 0, 0]
        assert metrics["failures"][stairs] == [1, 1, 0]
    finally:
        gs.destroy()


@pytest.mark.parametrize("clearance", (0.0, 1.0))
def test_ramp_exit_retains_drop_and_delays_training_reset(clearance):
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            2 * len(KINDS), ControlConfig(), VelocityTrackingConfig(),
            TerrainCurriculumConfig(
                ramp_angles_deg=(8.0,), stair_rises_m=(0.045,),
                obstacle_heights_m=(0.055,), downhill_fraction=0.5,
                ramp_exit_clearance_m=clearance,
            ),
        )
        terrain = env.terrain
        ramp = terrain.kind == KINDS.index("ramp")
        up = (ramp & ~terrain.downhill).nonzero(as_tuple=True)[0].item()
        down = (ramp & terrain.downhill).nonzero(as_tuple=True)[0].item()
        course = next(c for c in terrain.courses if c["terrain"] == "ramp"
                      and c.get("direction") != "downhill")
        boxes, old_finish = terrain_course(
            "ramp", TerrainParameters(**course["parameters"]), course["seed"]
        )
        edge = boxes[-1].center_m[0] + boxes[-1].half_size_m[0]
        assert edge == pytest.approx(3.85)
        expected = edge + clearance if clearance else old_finish
        assert terrain.finish_x_m()[up].item() == pytest.approx(expected)
        down_course = next(c for c in terrain.courses if c["terrain"] == "ramp"
                           and c.get("direction") == "downhill")
        _, down_finish, _ = descending_course(
            "ramp", TerrainParameters(**down_course["parameters"]), down_course["seed"]
        )
        assert terrain.finish_x_m()[down].item() == pytest.approx(down_finish)
        origin = terrain.origin_y()[up].item()
        query = torch.tensor([[[edge - 0.01, origin], [edge + 0.01, origin]]])
        heights = terrain.height_at(query, env_indices=torch.tensor([up]))[0]
        assert heights[0].item() == pytest.approx(1.2 * np.tan(np.deg2rad(8)), abs=1e-5)
        assert heights[1].item() == 0
        qpos = env.robot.get_qpos().clone()
        x, y, z = env.robot.get_link("base").joints[0].qs_idx_local[:3]
        qpos[up, x] = old_finish + 0.05
        qpos[up, y] = origin
        qpos[up, z] = heights[0] + env.control.standing_spawn_height_m
        env.robot.set_qpos(qpos, zero_velocity=True)
        outcome = env.step(torch.zeros(env.num_envs, ACTION_SIZE))
        assert not outcome.terminated[up]
        assert outcome.truncated[up].item() == (clearance == 0)
        if clearance:
            qpos = env.robot.get_qpos().clone()
            qpos[up, x] = expected + 0.05
            qpos[up, y] = origin
            qpos[up, z] = env.control.standing_spawn_height_m
            env.robot.set_qpos(qpos, zero_velocity=True)
            outcome = env.step(torch.zeros(env.num_envs, ACTION_SIZE))
            assert outcome.truncated[up] and not outcome.terminated[up]
    finally:
        gs.destroy()


@pytest.mark.parametrize("clearance", (-0.1, float("nan"), float("inf")))
def test_invalid_ramp_exit_clearance(clearance):
    pytest.importorskip("genesis")
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    with pytest.raises(ValueError, match="ramp exit clearance"):
        TerrainCurriculumConfig(ramp_exit_clearance_m=clearance)


@pytest.mark.parametrize("speeds", ((0.0,), (-0.1,), (0.8, 0.5), (float("nan"),), (float("inf"),)))
def test_invalid_crossing_speed_bins(speeds):
    pytest.importorskip("genesis")
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    for kind in ("ramp", "stair", "obstacle", "rough", "rubble"):
        with pytest.raises(ValueError, match="crossing speeds must be finite"):
            TerrainCurriculumConfig(**{f"{kind}_crossing_speeds_m_s": speeds})


@pytest.mark.parametrize("kind", ("ramp", "stair", "obstacle", "rough", "rubble"))
def test_crossing_speed_bins_respect_checkpoint_command_limit(kind):
    pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    with pytest.raises(ValueError, match="crossing speeds exceed"):
        Go2VelocityTracking(
            1,
            ControlConfig(),
            VelocityTrackingConfig(),
            TerrainCurriculumConfig(**{f"{kind}_crossing_speeds_m_s": (0.5, 1.2)}),
        )


@pytest.mark.parametrize("enabled", (False, True))
def test_crossing_speed_bins_reach_actor_and_rollout_metrics(enabled):
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig
    from go2_stride.mujoco.terrain import KINDS

    speeds = (0.5, 0.8, 1.2)
    config = (
        {
            f"{kind}_crossing_speeds_m_s": (0.5, 1.5, 2.8) if kind == "ramp" else speeds
            for kind in ("ramp", "stair", "obstacle", "rough", "rubble")
        }
        if enabled
        else {}
    )
    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            8 * len(KINDS),
            ControlConfig(forward_speed_limit_m_s=2.8),
            VelocityTrackingConfig(),
            TerrainCurriculumConfig(
                course_split="rough-development",
                ramp_angles_deg=(2.0,),
                stair_rises_m=(0.02,),
                obstacle_heights_m=(0.02,),
                rough_heights_m=(0.02,),
                downhill_fraction=0.25,
                **config,
            ),
        )
        original = env.commands.clone()
        for kind in ("ramp", "stairs", "obstacles", "rough", "rubble"):
            mask = (env.terrain.kind == KINDS.index(kind)) & ~env.terrain.downhill
            key = f"{kind.removesuffix('s')}_crossing_speeds_m_s"
            expected = config[key] if enabled else (0.5,)
            assert sorted(set(env.commands[mask, 0].tolist())) == pytest.approx(sorted(expected))
            actor, _ = env.observations()
            torch.testing.assert_close(actor[mask, 0], env.commands[mask, 0])
        for kind in ("ramp", "stairs"):
            mask = env.terrain.downhill & (env.terrain.kind == KINDS.index(kind))
            expected = [0.5, 0.8] if enabled and kind == "stairs" else [0.5, 0.5]
            assert env.commands[mask, 0].tolist() == pytest.approx(expected)
        env._reset(torch.ones(env.num_envs, dtype=torch.bool))
        torch.testing.assert_close(
            env.commands[env.terrain.crossing], original[env.terrain.crossing]
        )
        # One genuine straight-command step and one stop/turn frame. Only the
        # first should count as exposure to the configured straight speeds.
        sampled = torch.stack((env.commands.clone(), env.commands.clone()))
        sampled[1, :, 2] = 0.3
        metrics = env.terrain.metrics(sampled)
        if enabled:
            assert set(metrics["crossing_speed"]) == {"ramp", "stairs", "rough", "rubble"}
            assert sum(metrics["obstacle_speed"]["command_steps"]) == 8
            for kind, group in metrics["crossing_speed"].items():
                assert all(count > 0 for count in group["command_steps"])
                assert sum(group["command_steps"]) == group["environments"]
        else:
            assert "crossing_speed" not in metrics
    finally:
        gs.destroy()


def test_course_heights_match_mujoco_and_crossing_relocates_to_the_next_level(tmp_path) -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig
    from go2_stride.perception import HEIGHT_PROBES_M

    stair_exit_clearance_m = 0.45
    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            len(KINDS),
            ControlConfig(),
            VelocityTrackingConfig(),
            TerrainCurriculumConfig(
                crossing_pause_s=1.0, stair_exit_clearance_m=stair_exit_clearance_m
            ),
        )
        terrain = env.terrain
        _, held_out_seed = TERRAIN_SETS["held-out"]
        for course in terrain.courses:
            kind, level = course["terrain"], course["level"]
            kind_index = KINDS.index(kind)
            terrain.level[kind_index] = level
            assert course["seed"] != held_out_seed
            scene = generate_terrain(
                tmp_path / f"{kind}-{level}",
                kind,
                seed=course["seed"],
                parameter_overrides=course["parameters"],
            )
            model = mujoco.MjModel.from_xml_path(str(scene))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            points_xy = [(x, y) for x in (0.71, 0.98, 1.22, 1.45, 1.72, 2.25) for y in (0.0, 0.2)]
            query = torch.tensor(points_xy).expand(len(KINDS), -1, -1).clone()
            query[..., 1] += terrain.origin_y()[:, None]
            heights = terrain.height_at(query)[kind_index].numpy()
            mujoco_heights = [
                1.0
                - mujoco.mj_ray(
                    model,
                    data,
                    np.array([x, y, 1.0]),
                    np.array([0.0, 0.0, -1.0]),
                    None,
                    True,
                    -1,
                    np.empty(1, dtype=np.int32),
                )
                for x, y in points_xy
            ]
            np.testing.assert_allclose(heights, mujoco_heights, atol=2e-6)

            if kind == "stairs" and level == 0:
                platform = model.geom("stride_stair_platform")
                platform_far_x = data.geom_xpos[platform.id, 0] + platform.size[0]
                platform_top = data.geom_xpos[platform.id, 2] + platform.size[2]
                old_stair_finish = json.loads(scene.with_name("terrain.json").read_text())[
                    "route_goal_x_m"
                ]
                stair_finish = platform_far_x + stair_exit_clearance_m
                assert course["finish_x_m"] == pytest.approx(stair_finish)

        terrain.level.zero_()
        ramp = KINDS.index("ramp")
        first_ramp = next(course for course in terrain.courses if course["terrain"] == "ramp")
        finish_x = first_ramp["finish_x_m"]
        position_indices = env.robot.get_link("base").joints[0].qs_idx_local[:3]
        qpos = env.robot.get_qpos().clone()
        qpos[ramp, position_indices[0]] = finish_x + 0.05
        qpos[ramp, position_indices[2]] += 0.05
        env.robot.set_qpos(qpos, zero_velocity=True)
        outcome = env.step(torch.zeros(len(KINDS), ACTION_SIZE))
        assert outcome.truncated[ramp] and not outcome.terminated[ramp]
        assert terrain.level[ramp] == 1
        assert env.state.base_pos[ramp, 0] == pytest.approx(0.0, abs=1e-6)
        assert env.state.base_pos[ramp, 1] == terrain.origin_y()[ramp]
        assert terrain.metrics()["crossings"][ramp] == [1, 0, 0]

        qpos = env.robot.get_qpos().clone()
        qpos[ramp, position_indices[1]] += 1.2
        env.robot.set_qpos(qpos, zero_velocity=True)
        outcome = env.step(torch.zeros(len(KINDS), ACTION_SIZE))
        assert outcome.terminated[ramp] and not outcome.fell[ramp]
        assert terrain.level[ramp] == 0
        assert terrain.metrics()["failures"][ramp] == [0, 1, 0]

        stairs = KINDS.index("stairs")
        qpos = env.robot.get_qpos().clone()
        standing_height = qpos[stairs, position_indices[2]].item()
        qpos[stairs, position_indices[0]] = old_stair_finish + 0.05
        qpos[stairs, position_indices[2]] = standing_height + platform_top
        env.robot.set_qpos(qpos, zero_velocity=True)
        outcome = env.step(torch.zeros(len(KINDS), ACTION_SIZE))
        assert not outcome.truncated[stairs] and not outcome.terminated[stairs]
        assert terrain.level[stairs] == 0

        qpos = env.robot.get_qpos().clone()
        qpos[stairs, position_indices[0]] = stair_finish + 0.05
        qpos[stairs, position_indices[2]] = standing_height
        env.robot.set_qpos(qpos, zero_velocity=True)
        outcome = env.step(torch.zeros(len(KINDS), ACTION_SIZE))
        assert outcome.truncated[stairs] and not outcome.terminated[stairs]
        assert terrain.level[stairs] == 1
        assert terrain.metrics()["crossings"][stairs] == [1, 0, 0]

        obstacles = KINDS.index("obstacles")
        obstacle_route = json.loads((tmp_path / "obstacles-0" / "terrain.json").read_text())
        qpos = env.robot.get_qpos().clone()
        qpos[obstacles, position_indices[0]] = obstacle_route["route_goal_x_m"] + 0.05
        qpos[obstacles, position_indices[1]] += obstacle_route["route_half_width_m"] - 0.05
        env.robot.set_qpos(qpos, zero_velocity=True)
        outcome = env.step(torch.zeros(len(KINDS), ACTION_SIZE))
        assert outcome.truncated[obstacles] and not outcome.terminated[obstacles]
        assert terrain.level[obstacles] == 1
        assert terrain.metrics()["crossings"][obstacles] == [1, 0, 0]

        # Reproduce the published checkpoint's out-of-lane finish on the next course.
        qpos = env.robot.get_qpos().clone()
        qpos[obstacles, position_indices[0]] = 2.252
        qpos[obstacles, position_indices[1]] -= 0.521
        env.robot.set_qpos(qpos, zero_velocity=True)
        outcome = env.step(torch.zeros(len(KINDS), ACTION_SIZE))
        assert outcome.terminated[obstacles] and not outcome.truncated[obstacles]
        assert not outcome.fell[obstacles]
        assert terrain.level[obstacles] == 0
        assert terrain.metrics()["failures"][obstacles] == [0, 1, 0]

        actor_obs, critic_obs = env.observations()
        assert actor_obs.shape == (len(KINDS), OBSERVATION_SIZE)
        assert critic_obs.shape == (len(KINDS), OBSERVATION_SIZE + 3 + len(HEIGHT_PROBES_M))
        torch.testing.assert_close(critic_obs[:, :OBSERVATION_SIZE], actor_obs)

        env.episode_steps.fill_(env.command_steps - 1)
        env.step(torch.zeros(len(KINDS), ACTION_SIZE))
        torch.testing.assert_close(env.commands[terrain.crossing], torch.zeros(3, 3))
        env.episode_steps.fill_(env.command_steps + env.crossing_pause_steps - 1)
        env.step(torch.zeros(len(KINDS), ACTION_SIZE))
        expected = torch.tensor((0.50, 0.0, 0.0)).expand(3, -1)
        torch.testing.assert_close(env.commands[terrain.crossing], expected)
    finally:
        gs.destroy()


def test_platform_starts_keep_their_level_and_bookkeeping_after_reset() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig
    from go2_stride.robot import GO2_STANDING_BASE_POS_M

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            12,
            ControlConfig(),
            VelocityTrackingConfig(),
            TerrainCurriculumConfig(
                stair_exit_clearance_m=0.75,
                stair_crossing_speed_m_s=0.34,
                stair_platform_start_fraction=0.5,
            ),
        )
        terrain = env.terrain
        stairs = KINDS.index("stairs")
        assert terrain.kind.bincount().tolist() == [3, 3, 3, 3]
        assert terrain.platform_indices.tolist() == [10]
        assert terrain.metrics()["level_counts"][stairs] == [2, 0, 0]
        platform = 10
        ground = 2
        start = env.state.base_pos[platform].clone()
        assert start.tolist() == pytest.approx(
            [2.86, terrain.origin_y()[platform].item(), GO2_STANDING_BASE_POS_M[2] + 0.18]
        )
        assert env.state.base_pos[ground, 0].item() == 0
        assert env.commands[platform, 0].item() == pytest.approx(0.34)
        assert env.commands[ground, 0].item() == pytest.approx(0.34)

        x, y, z = env.robot.get_link("base").joints[0].qs_idx_local[:3]
        qpos = env.robot.get_qpos().clone()
        qpos[[platform, ground], x] = 4.41
        qpos[[platform, ground], z] = GO2_STANDING_BASE_POS_M[2]
        env.robot.set_qpos(qpos, zero_velocity=True)
        outcome = env.step(torch.zeros(env.num_envs, ACTION_SIZE))
        assert outcome.truncated[[platform, ground]].all()
        assert not outcome.terminated[[platform, ground]].any()
        assert terrain.level[[platform, ground]].tolist() == [2, 1]
        torch.testing.assert_close(env.state.base_pos[platform], start)
        assert env.state.base_pos[ground, 0].item() == 0
        assert terrain.metrics()["crossings"][stairs] == [1, 0, 0]
        assert terrain.metrics()["stair_platform"] == {
            "environments": 1,
            "crossings": 1,
            "failures": 0,
        }

        qpos = env.robot.get_qpos().clone()
        qpos[platform, y] += 1.2
        env.robot.set_qpos(qpos, zero_velocity=True)
        outcome = env.step(torch.zeros(env.num_envs, ACTION_SIZE))
        assert outcome.terminated[platform] and not outcome.fell[platform]
        assert terrain.level[platform].item() == 2
        torch.testing.assert_close(env.state.base_pos[platform], start)
        assert terrain.metrics()["failures"][stairs] == [0, 0, 0]
        assert terrain.metrics()["stair_platform"]["failures"] == 1
        assert terrain.metrics()["stair_direction"]["uphill"] == {
            "environments": 2,
            "crossings": [1, 0, 0],
            "failures": [0, 0, 0],
        }
    finally:
        gs.destroy()


def test_fixed_maximum_stairs_restart_at_ground_and_keep_counting() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig
    from go2_stride.robot import GO2_STANDING_BASE_POS_M

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            12,
            ControlConfig(),
            VelocityTrackingConfig(),
            TerrainCurriculumConfig(
                stair_exit_clearance_m=0.75,
                stair_platform_start_fraction=0.34,
                stair_fixed_max_fraction=0.34,
            ),
        )
        terrain = env.terrain
        stairs = KINDS.index("stairs")
        fixed, regular, platform = (terrain.kind == stairs).nonzero(as_tuple=True)[0].tolist()
        assert terrain.level[[fixed, regular, platform]].tolist() == [2, 0, 2]
        assert env.state.base_pos[fixed, 0].item() == 0
        assert env.state.base_pos[platform, 0].item() > 0
        assert terrain.metrics()["level_counts"][stairs] == [1, 0, 1]

        x, y, z = env.robot.get_link("base").joints[0].qs_idx_local[:3]
        qpos = env.robot.get_qpos().clone()
        qpos[[fixed, regular], x] = 4.41
        qpos[[fixed, regular], z] = GO2_STANDING_BASE_POS_M[2]
        env.robot.set_qpos(qpos, zero_velocity=True)
        outcome = env.step(torch.zeros(env.num_envs, ACTION_SIZE))
        assert outcome.truncated[[fixed, regular]].all()
        assert not outcome.terminated[[fixed, regular]].any()
        assert terrain.level[[fixed, regular, platform]].tolist() == [2, 1, 2]
        assert terrain.metrics()["crossings"][stairs] == [1, 0, 1]

        qpos = env.robot.get_qpos().clone()
        qpos[[fixed, regular], y] += 1.2
        env.robot.set_qpos(qpos, zero_velocity=True)
        outcome = env.step(torch.zeros(env.num_envs, ACTION_SIZE))
        assert outcome.terminated[[fixed, regular]].all()
        assert not outcome.fell[[fixed, regular]].any()
        assert terrain.level[[fixed, regular, platform]].tolist() == [2, 0, 2]
        assert terrain.metrics()["failures"][stairs] == [0, 1, 1]
        directions = terrain.metrics()["stair_direction"]
        assert directions["uphill"] == {
            "environments": 2,
            "crossings": [1, 0, 1],
            "failures": [0, 1, 1],
        }
        assert directions["downhill"]["environments"] == 0
        assert env.state.base_pos[fixed, 0].item() == 0
        assert env.state.base_pos[fixed, 1] == terrain.origin_y()[fixed]
        assert env.state.base_pos[platform, 0].item() > 0
    finally:
        gs.destroy()


def test_fixed_maximum_obstacles_keep_the_course_speed_and_outcome_counts() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            12,
            ControlConfig(),
            VelocityTrackingConfig(),
            TerrainCurriculumConfig(
                obstacle_layouts_per_level=2,
                obstacle_crossing_speeds_m_s=(0.34, 0.50),
                obstacle_fixed_max_fraction=0.34,
                stair_fixed_max_fraction=0.34,
            ),
        )
        terrain = env.terrain
        obstacles = KINDS.index("obstacles")
        fixed, regular, other_layout = (
            (terrain.kind == obstacles).nonzero(as_tuple=True)[0].tolist()
        )
        assert terrain.level[[fixed, regular, other_layout]].tolist() == [2, 0, 0]
        assert terrain.metrics()["level_counts"][KINDS.index("stairs")] == [2, 0, 1]
        assert env.commands[[fixed, regular], 0].tolist() == pytest.approx([0.34, 0.50])

        x, y = env.robot.get_link("base").joints[0].qs_idx_local[:2]
        qpos = env.robot.get_qpos().clone()
        qpos[[fixed, regular], x] = 4.5
        env.robot.set_qpos(qpos, zero_velocity=True)
        outcome = env.step(torch.zeros(env.num_envs, ACTION_SIZE))
        assert outcome.truncated[[fixed, regular]].all()
        assert not outcome.terminated[[fixed, regular]].any()
        assert terrain.level[[fixed, regular, other_layout]].tolist() == [2, 1, 0]
        assert terrain.metrics()["crossings"][obstacles] == [1, 0, 1]

        qpos = env.robot.get_qpos().clone()
        qpos[[fixed, regular], y] += 1.2
        env.robot.set_qpos(qpos, zero_velocity=True)
        outcome = env.step(torch.zeros(env.num_envs, ACTION_SIZE))
        assert outcome.terminated[[fixed, regular]].all()
        assert not outcome.fell[[fixed, regular]].any()
        assert terrain.level[[fixed, regular, other_layout]].tolist() == [2, 0, 0]
        assert env.state.base_pos[fixed, 0].item() == 0
        assert env.state.base_pos[fixed, 1] == terrain.origin_y()[fixed]
        assert env.commands[[fixed, regular], 0].tolist() == pytest.approx([0.34, 0.50])

        metrics = terrain.metrics()
        assert metrics["failures"][obstacles] == [0, 1, 1]
        assert metrics["obstacle_speed"]["crossings"][0] == [0, 0, 1]
        assert metrics["obstacle_speed"]["lane_exits"][0] == [0, 0, 1]
        assert metrics["obstacle_layouts"]["crossings"][0] == [1, 0, 1]
        assert metrics["obstacle_layouts"]["route_exits"][0] == [0, 1, 1]
    finally:
        gs.destroy()


def test_command_modes_resample_on_flat_without_changing_crossing_commands() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    gs.init(backend=gs.cpu, seed=7, logging_level="error")
    try:
        env = Go2VelocityTracking(
            12,
            ControlConfig(),
            VelocityTrackingConfig(mix_command_axes=True, command_mode_weights=(0, 1, 0, 1, 0)),
            TerrainCurriculumConfig(flat_envs_per_group=3, stair_crossing_speed_m_s=0.34),
        )
        terrain = env.terrain
        assert terrain.kind.bincount().tolist() == [6, 2, 2, 2]
        commands = []
        resample = torch.ones(env.num_envs, dtype=torch.bool)
        stairs = terrain.kind == KINDS.index("stairs")
        other_crossings = terrain.crossing & ~stairs
        expected_stairs = torch.tensor((0.34, 0.0, 0.0)).expand(2, -1)
        expected_other = torch.tensor((0.50, 0.0, 0.0)).expand(4, -1)
        for _ in range(12):
            env._sample_commands(resample)
            torch.testing.assert_close(env.commands[stairs], expected_stairs)
            torch.testing.assert_close(env.commands[other_crossings], expected_other)
            commands.append(env.commands[~terrain.crossing])
        flat = torch.cat(commands)
        assert flat[:, (0, 2)].count_nonzero() == 0
        assert (flat[:, 1] == 0).any() and (flat[:, 1] > 0).any() and (flat[:, 1] < 0).any()
    finally:
        gs.destroy()


def test_obstacle_speed_groups_keep_their_commands_and_route_counts() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            8,
            ControlConfig(),
            VelocityTrackingConfig(),
            TerrainCurriculumConfig(
                obstacle_crossing_speeds_m_s=(0.34, 0.50), crossing_pause_s=1.0
            ),
        )
        obstacles = (env.terrain.kind == KINDS.index("obstacles")).nonzero().flatten()
        actions = torch.zeros(env.num_envs, ACTION_SIZE)
        moving = env.commands.clone()
        torch.testing.assert_close(moving[obstacles, 0], torch.tensor((0.34, 0.50)))
        env.episode_steps.fill_(env.command_steps - 1)
        env.step(actions)
        paused = env.commands.clone()
        torch.testing.assert_close(paused[obstacles], torch.zeros(2, 3))
        env.episode_steps.fill_(env.command_steps + env.crossing_pause_steps - 1)
        env.step(actions)
        resumed = env.commands.clone()
        torch.testing.assert_close(resumed[obstacles], moving[obstacles])

        x, y, _ = env.robot.get_link("base").joints[0].qs_idx_local[:3]
        slow, fast = obstacles.tolist()
        qpos = env.robot.get_qpos().clone()
        qpos[slow, x] = 2.30
        qpos[fast, y] += 0.5
        env.robot.set_qpos(qpos, zero_velocity=True)
        step = env.step(actions)
        assert step.truncated[slow] and not step.terminated[slow]
        assert step.terminated[fast] and not step.fell[fast]
        stats = env.terrain.metrics(torch.stack((moving, paused, resumed)))["obstacle_speed"]
        assert stats["command_steps"] == [2, 2]
        assert stats["crossings"] == [[1, 0, 0], [0, 0, 0]]
        assert stats["failures"] == [[0, 0, 0], [1, 0, 0]]
        assert stats["lane_exits"] == [[0, 0, 0], [1, 0, 0]]
    finally:
        gs.destroy()


def test_climb_posture_scales_gate_by_terrain_kind_and_stumble_mask() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            12,
            ControlConfig(),
            VelocityTrackingConfig(feet_stumble=0.1),
            TerrainCurriculumConfig(),
        )
        assert env._climb_posture_scales is None
        force = torch.zeros(env.num_envs, max(env.feet) + 1, 3)
        force[0, env.feet[0]] = torch.tensor((10.0, 0.0, 1.0))
        force[1, env.feet[0]] = torch.tensor((3.0, 0.0, 1.0))
        force[2, env.feet[0]] = torch.tensor((0.0, 0.0, 10.0))
        mask = env._feet_stumble_mask(force)
        assert mask[0] and not mask[1] and not mask[2]
        transition = env.step(torch.zeros(env.num_envs, ACTION_SIZE))
        assert torch.isfinite(transition.reward).all()
    finally:
        gs.destroy()

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            12,
            ControlConfig(),
            VelocityTrackingConfig(
                climb_upright_scale=0.0,
                climb_base_height_scale=0.5,
                climb_vertical_velocity_scale=0.25,
            ),
            TerrainCurriculumConfig(),
        )
        assert env._climb_posture_scales is not None
        climb = (env.terrain.kind == KINDS.index("stairs")) | (
            env.terrain.kind == KINDS.index("obstacles")
        )
        assert climb.any() and not climb.all()
        relaxed = env._climb_posture_scales.new_tensor((0.0, 0.5, 0.25)).expand(
            int(climb.sum()), -1
        )
        torch.testing.assert_close(env._climb_posture_scales[climb], relaxed)
        torch.testing.assert_close(
            env._climb_posture_scales[~climb],
            env._climb_posture_scales.new_ones(3).expand(int((~climb).sum()), -1),
        )
        transition = env.step(torch.zeros(env.num_envs, ACTION_SIZE))
        assert torch.isfinite(transition.reward).all()
    finally:
        gs.destroy()


@pytest.mark.parametrize(
    ("field", "message"),
    (
        ("climb_upright_scale", "Climb upright scale"),
        ("climb_base_height_scale", "Climb base height scale"),
        ("climb_vertical_velocity_scale", "Climb vertical velocity scale"),
        ("feet_stumble", "Feet stumble weight"),
    ),
)
def test_climb_and_stumble_config_rejects_invalid_values(field, message) -> None:
    pytest.importorskip("genesis")
    from go2_stride.genesis.env import VelocityTrackingConfig

    for value in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match=message):
            VelocityTrackingConfig(**{field: value})


def test_obstacle_layouts_match_seeded_collision_geometry_and_balance_speeds(tmp_path) -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            16,
            ControlConfig(),
            VelocityTrackingConfig(),
            TerrainCurriculumConfig(
                obstacle_layouts_per_level=2, obstacle_crossing_speeds_m_s=(0.34, 0.50)
            ),
        )
        terrain = env.terrain
        obstacles = (terrain.kind == KINDS.index("obstacles")).nonzero(as_tuple=True)[0]
        torch.testing.assert_close(
            terrain.crossing_commands[obstacles, 0], torch.tensor((0.34, 0.50, 0.34, 0.50))
        )
        origins = terrain.origin_y()[obstacles]
        assert origins[0] == origins[1]
        assert origins[2] == origins[3]
        assert origins[0] != origins[2]
        courses = [
            course
            for course in terrain.courses
            if course["terrain"] == "obstacles" and course["level"] == 0
        ]
        assert len(courses) == 2
        assert len({course["seed"] for course in courses}) == 2
        for course in courses:
            layout = course["layout"]
            scene = generate_terrain(
                tmp_path / str(layout),
                "obstacles",
                seed=course["seed"],
                parameter_overrides=course["parameters"],
            )
            model = mujoco.MjModel.from_xml_path(str(scene))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            centers = np.array([model.geom(f"stride_obstacle_{n}").pos for n in range(4)])
            points = torch.tensor(centers[:, :2], dtype=torch.float)
            indices = obstacles[2 * layout : 2 * layout + 2]
            query = points.expand(2, -1, -1).clone()
            query[..., 1] += terrain.origin_y()[indices, None]
            actual = terrain.height_at(query, env_indices=indices)
            expected = torch.tensor(2 * centers[:, 2], dtype=torch.float).expand_as(actual)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=0)

        crossing = env.state.base_pos.clone()
        crossing[obstacles, 0] = courses[0]["finish_x_m"] + 0.02
        success, outside = terrain.route_status(crossing)
        assert success[obstacles].all() and not outside[obstacles].any()
        terrain.advance(success, success, outside)
        assert terrain.metrics()["obstacle_layouts"]["crossings"] == [[2, 0, 0], [2, 0, 0]]
        assert terrain.level[obstacles].tolist() == [1] * 4
    finally:
        gs.destroy()


def test_rubble_layouts_match_seeded_heights_and_record_course_outcomes(tmp_path) -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        env = Go2VelocityTracking(
            24,
            ControlConfig(),
            VelocityTrackingConfig(),
            TerrainCurriculumConfig(
                course_split="rough-development",
                rough_heights_m=(0.06, 0.09, 0.12),
                rubble_layouts_per_level=2,
                rubble_crossing_speeds_m_s=(0.5, 0.9),
                downhill_fraction=0.5,
            ),
        )
        terrain = env.terrain
        rubble = (terrain.kind == terrain.kinds.index("rubble")).nonzero(as_tuple=True)[0]
        origins = terrain.origin_y()[rubble]
        assert origins[0] == origins[1] and origins[2] == origins[3]
        assert origins[0] != origins[2]
        torch.testing.assert_close(
            terrain.crossing_commands[rubble, 0], torch.tensor((0.5, 0.9, 0.5, 0.9))
        )
        courses = [
            course
            for course in terrain.courses
            if course["terrain"] == "rubble" and course["level"] == 0
        ]
        assert len(courses) == 2
        assert len({course["seed"] for course in courses}) == 2
        local_xy = torch.tensor(((1.01, -0.16), (1.36, 0.04), (1.72, 0.26)))
        sampled_heights = []
        for course in courses:
            layout = course["layout"]
            scene = generate_terrain(
                tmp_path / str(layout),
                "rubble",
                "rough-development",
                seed=course["seed"],
                parameter_overrides=course["parameters"],
            )
            model = mujoco.MjModel.from_xml_path(str(scene))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            indices = rubble[2 * layout : 2 * layout + 2]
            probes = local_xy.expand(2, -1, -1).clone()
            probes[..., 1] += terrain.origin_y()[indices, None]
            heights = terrain.height_at(probes, env_indices=indices)
            expected = [
                1.0
                - mujoco.mj_ray(
                    model,
                    data,
                    np.array([x, y, 1.0]),
                    np.array([0.0, 0.0, -1.0]),
                    None,
                    True,
                    -1,
                    np.empty(1, dtype=np.int32),
                )
                for x, y in local_xy.tolist()
            ]
            torch.testing.assert_close(
                heights, torch.tensor(expected).expand_as(heights), atol=5e-5, rtol=0
            )
            sampled_heights.append(heights[0])
        assert not torch.allclose(*sampled_heights)

        x, y = env.robot.get_link("base").joints[0].qs_idx_local[:2]
        qpos = env.robot.get_qpos().clone()
        qpos[rubble[0], x] = courses[0]["finish_x_m"] + 0.1
        qpos[rubble[2], y] += 1.2
        env.robot.set_qpos(qpos, zero_velocity=True)
        outcome = env.step(torch.zeros(env.num_envs, ACTION_SIZE))
        assert outcome.truncated[rubble[0]] and outcome.terminated[rubble[2]]
        metrics = terrain.metrics()["rubble_layouts"]
        assert metrics["crossings"] == [[1, 0, 0], [0, 0, 0]]
        assert metrics["route_exits"] == [[0, 0, 0], [1, 0, 0]]
        assert env.state.base_pos[rubble[0], 1] == terrain.origin_y()[rubble[0]]
    finally:
        gs.destroy()


def test_stair_round_trip_fraction_is_validated() -> None:
    pytest.importorskip("genesis")
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    for value in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="round-trip fraction"):
            TerrainCurriculumConfig(stair_round_trip_fraction=value)
    assert TerrainCurriculumConfig().stair_round_trip_fraction == 0.0


def test_stair_round_trip_course_covers_up_and_down_before_finish() -> None:
    gs = pytest.importorskip("genesis")
    from go2_stride.genesis.env import Go2VelocityTracking, VelocityTrackingConfig
    from go2_stride.genesis.terrain import TerrainCurriculumConfig

    gs.init(backend=gs.cpu, seed=1, logging_level="error")
    try:
        count = len(KINDS) * 4
        env = Go2VelocityTracking(
            count,
            ControlConfig(),
            VelocityTrackingConfig(),
            TerrainCurriculumConfig(
                stair_round_trip_fraction=0.5,
                downhill_fraction=0.5,
                stair_exit_clearance_m=0.4,
            ),
        )
        terrain = env.terrain
        stairs = KINDS.index("stairs")
        indices = (terrain.kind == stairs).nonzero(as_tuple=True)[0]
        round_trip = indices[terrain.round_trip[indices]]
        downhill = indices[terrain.downhill[indices]]
        assert round_trip.numel() == 2
        assert downhill.numel() == 1
        assert not terrain.round_trip[downhill].any()

        index = round_trip[0].item()
        course = next(
            course
            for course in terrain.courses
            if course.get("round_trip") and course["level"] == terrain.level[index]
        )
        parameters = TerrainParameters(**course["parameters"])
        boxes, finish = stair_round_trip_course(parameters, course["seed"])
        assert course["finish_x_m"] == pytest.approx(finish + 0.4)
        assert boxes[-1].name.startswith("stride_descent_")
        assert boxes[-1].center_m[2] < parameters.stair_rise_m

        position = env.robot.get_pos().clone()
        position[index, 0] = finish - 0.05
        position[index, 1] = terrain.origin_y()[index]
        env_indices = torch.tensor([index], device=env.device)
        heights = terrain.height_at(position[index : index + 1], env_indices=env_indices)
        assert heights[0, 0].item() == pytest.approx(0.0, abs=1e-3)

        position[index, 0] = course["finish_x_m"] + 0.02
        crossed, outside = terrain.route_status(position)
        assert crossed[index].item()
        assert not outside[index].item()

        success = torch.zeros(count, dtype=torch.bool, device=env.device)
        success[round_trip] = True
        terrain.advance(success, success, torch.zeros_like(success))
        terrain.advance(success, torch.zeros_like(success), success)
        metrics = terrain.metrics()
        assert metrics["stair_round_trip"] == {
            "environments": 2,
            "crossings": [2, 0, 0],
            "failures": [0, 2, 0],
            "route_exits": [0, 2, 0],
        }
        assert metrics["crossings"][stairs] == [2, 0, 0]
        assert metrics["failures"][stairs] == [0, 2, 0]
        for direction in ("uphill", "downhill"):
            assert metrics["stair_direction"][direction] == {
                "environments": 1,
                "crossings": [0, 0, 0],
                "failures": [0, 0, 0],
            }
    finally:
        gs.destroy()
