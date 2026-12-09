# 台阶爬升速度对齐与停步课程（#539）

对应 Issue：[#539](https://github.com/Mtrya/go2-stride/issues/539)

## 问题

[#535](https://github.com/Mtrya/go2-stride/issues/535) / [#538](https://github.com/Mtrya/go2-stride/pull/538) 把 `stairs` 验收场景的顶平台修正为 4.0 m 后，末段摔倒消除，但开发集 `stairs` 仍有两个行为缺口：

- `approach/vx_rmse ≈ 0.198 m/s`（容差 0.15）：验收命令 0.45 m/s，训练却用 `stair_crossing_speed_m_s = 0.34`；
- `terrain-stop` 失败：训练的地形停步课程只作用于 ramp/rough/rubble，stairs 从未被要求停住。

## 做法

- 新增可关闭的 `TerrainCurriculumConfig.maneuver_stairs`（默认关闭，现有配方行为不变）；启用后 `TerrainManeuvers` 的 eligible 集合加入 stairs。`maneuver_kinds()` 返回本次参与停步课程的地形。
- 新配方 `configs/perceptive-v2-stage-c-stairs-speed.toml`：相对 #530 关闭门控的巩固配方只改三处——`iterations = 400`、`maneuver_stairs = true`、`stair_crossing_speed_m_s = 0.45`。
- 从 #530 巩固臂 `policy-0200.pt` 续训 400 次，1024 环境、seed 1；开发集 `--split dev --no-video`。

## 结果

训练：末次 reward 2.52、falls 1、停滞终止 10；台阶最高档 **1860 crossing / 137 failure（0.074）**；最后一个 batch 的台阶停步 72 步、转向 39/61 步、恢复 5 步，停步课程确实生效。

开发集 **11/17**：通过 `stand`、两组停步、`walk-and-trot`、`running-stop`、`speed-change`、`six-directions`、`ramp`、`rough`、`high-friction`；失败 `height`、`stairs`、`obstacles`、`rubble`、`low-friction`、`push-forward`、`extreme`。相对 #530（12/17）只少了 `push-forward`，按单种子噪声量级记录。

`stairs`：

| 指标 | #530 巩固臂 | #539 本臂 |
| --- | ---: | ---: |
| 完成步数 / 摔倒 | 517/695 摔倒 | **695/695，未摔倒** |
| 路线完成 / 最大 x | 是 / 3.767 m | 是 / 4.811 m |
| `approach` vx RMSE | 0.198（失败） | **0.110（通过）** |
| `terrain-stop` 水平速度 RMS | 0.275（失败） | 0.250（失败） |
| `terrain-stop` 四足着地 | 12% | 14% |
| `terrain-stop` 抬脚 | 9 | 8 |
| `terrain-stop` 关节速度 RMS | 1.85 | 1.71 |
| `terrain-stop` 支撑滑移 P95 | 0.53 | 0.46 |

停步段的轨迹说明了差距：命令在 2.3 s 变为 0，机器人在 3.5 s 已减速到 0.061 m/s（x=1.104 m），随后在 4.0 s 又加速到 0.257 m/s。评分窗口（3.3–4.3 s）包含这段恢复动作，因此速度、四足着地与抬脚判据仍不通过。机器人能在台阶上短暂减速，但没有形成评测要求的四足静态站立；支撑滑移 0.46 m/s 说明它是在台阶上滑动/换脚恢复，而不是站稳。

## 结论

1. **速度对齐有效。** `approach` 从 0.198 降到 0.110，首次通过；这是纯配置改动（0.34 → 0.45）。
2. **停步课程没有解决 `terrain-stop`。** 停步命令确实出现在训练中，但策略学到的不是评测位置上的四足静态站立；该段仍是 `stairs` 的最后行为缺口。
3. **整体开发集 11/17**，低于 #530 的 12/17（只少 `push-forward`，单种子）。`stairs` 仍未通过，因此本单的判据 1–4 未满足，作为部分成功的负结果记录。

## 下一步选项

- 把训练停步的触发位置从 `start_x + 0.15` 对齐到验收的 `start_x + 0.38`，并提高 stairs 的停步比例，检验“停得更深”是否可学；
- 在停步课程期间加入台阶专用的静止/四足接触奖励或终止条件，而不是只把前进命令置零；
- 如果 120 mm 台阶中段的四足静态站立被证明物理上不可达，把 `terrain-stop` 在 stairs 上的判据作为口径问题交团队决定，不自行放宽。

## 产物

- `src/go2_stride/genesis/terrain.py`：`maneuver_stairs` 与 `maneuver_kinds()`；
- `src/go2_stride/genesis/env.py`：停步课程使用配置的地形集合；
- `configs/perceptive-v2-stage-c-stairs-speed.toml`；
- 权重、训练日志、完整开发集输出：[go2-539-stairs-speed](https://github.com/Mtrya/go2-stride/releases/tag/go2-539-stairs-speed)。
