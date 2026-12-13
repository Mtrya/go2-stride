# Genesis training options

Use these examples with the [training entry point](../README.md#train-genesis). For the exact settings of the published policies, see the [technical report](technical-report.md).

## Posture and command range

For a new policy, add the following settings to its training TOML for a taller standing posture, a faster forward gear, and downhill practice. Repeat the three nominal joint targets in the documented FL, FR, RL, RR order. Set the forward bound in `command_ranges` as well so the trainer samples this gear.

```toml
[control]
nominal_joint_pos_rad = [0, 0.69, -1.38, 0, 0.69, -1.38, 0, 0.69, -1.38, 0, 0.69, -1.38]
standing_spawn_height_m = 0.34
standing_height_target_m = 0.315
base_height_range_m = [0.16, 0.32]
forward_speed_limit_m_s = 2.8

[environment]
command_ranges = [[-1.0, 2.8], [-0.5, 0.5], [-1.5, 1.5]]
sprint_min_forward_m_s = 1.6
sprint_base_height_scale = 0.5
sprint_vertical_velocity_scale = 0.25

[terrain]
downhill_fraction = 0.25
```

The live viewer reads the standing target and forward gear from the checkpoint. The lower bound includes the fixed acceptance test's 0.16 m command. The sprint scales apply on flat ground at normal commanded height. `downhill_fraction` assigns the stated share of eligible ramp and stair environments to courses that start on top and finish past the bottom edge.

## Ramp exit

To train the landing after an uphill ramp platform, set `terrain.ramp_exit_clearance_m = 1.0`. This keeps the platform and its drop, but moves the training finish to 1 m beyond its far edge (4.85 m on the development ramp). The default `0.0` keeps the previous uphill finish; independent downhill routes are unaffected. This is a training setting; fixed MuJoCo acceptance scenes retain their existing geometry and scoring.

## Speed coverage

Training crossing speeds can be distributed separately for uphill ramps, continuous rough ground and rubble. Empty lists (the default) retain the existing `crossing_speed_m_s`. Nonempty lists assign increasing positive speeds across environments of that kind and keep the assignment on reset; independent downhill routes keep their existing speed. For example:

```toml
[terrain]
ramp_crossing_speeds_m_s = [0.5, 1.5, 2.0, 2.8]
rough_crossing_speeds_m_s = [0.5, 0.8, 1.2]
rubble_crossing_speeds_m_s = [0.5, 0.8, 1.2]
```

The checkpoint's forward command limit must include every configured speed. `training.jsonl` records actual straight-command step counts by terrain and speed under `terrain.crossing_speed`; stop and turning frames are excluded. These counts establish command exposure, not successful traversal.

## Stair outcomes and descent

`training.jsonl` separates one-way stairs under `terrain.stair_direction.uphill` and `terrain.stair_direction.downhill`. Each has an `environments` count and cumulative `crossings` and `failures` arrays in order of increasing difficulty. Outcomes use the level before promotion or demotion. Subtract `uphill.crossings[-1]` at update 2800 from the value at 3200 in the same run to count top-level climbs over those 400 updates. Fixed maximum climbs count as uphill. The overall stair totals include both directions and round trips. Platform starts have their own counters in `terrain.stair_platform`.

To train the stair subcase of a straight-through route, set `terrain.stair_round_trip_fraction` to the share of eligible ascending stair environments that should climb, cross the top platform, then descend the same steps in one episode. The default `0.0` keeps the old uphill-only courses; round-trip and downhill selections do not overlap. If `stair_exit_clearance_m` is also set, the finish moves past the descent. `training.jsonl` records `terrain.stair_round_trip` crossings, failures and route exits. This is a training setting; fixed MuJoCo scenes are unchanged.

## Height curriculum

To learn deep postures one step at a time, add a height command curriculum. Off by default: the height command is sampled uniformly over `base_height_range_m` from the first update, as before. When on, it starts in a narrow band around the standing target, and each side moves one step towards the control range once the mean settled height error of the last `window_updates` updates stays below `promotion_error_m`. Steps within `settle_s` of a command change are not counted. The current band, window error and promotions are logged in `training.jsonl` under `height_command_curriculum`.

```toml
[environment.height_command_curriculum]
initial_half_width_m = 0.02
step_m = 0.02
promotion_error_m = 0.03
window_updates = 10
settle_s = 0.3
```

With `standing_height_target_m = 0.315` and `base_height_range_m = [0.16, 0.32]` the band starts at 0.295–0.32 m and widens only downwards. The published stage A, B and C candidates all track the top of that band to within 25 mm, so they pass it and the band deepens until the error reaches `promotion_error_m`. To continue from a checkpoint that already crouches part way, set `initial_low_m` and `initial_high_m` instead of the half width.
