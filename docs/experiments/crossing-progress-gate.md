# 地形 crossing 的进度门控奖励

[#519](https://github.com/Mtrya/go2-stride/issues/519) 检验 [#483](https://github.com/Mtrya/go2-stride/issues/483) 的停车套利能否从每步奖励侧打破：地形 crossing 且前进指令时，用实测前进速度对跟踪奖励做门控，让“站在台阶前”不再拿接近满额的速度/偏航分。#516 已证明只缩短停滞终止窗口不够。

## 机制

两版门控，均在 `configs/perceptive-v2-stage-c-progress-gate.toml` 开启：

1. **连续门控**：`progress = clamp(measured_vx / cmd_vx, 0, 1)`，`tracking_linear` 与 `tracking_yaw` 乘以 `progress`。停车 0，半速 0.5，正常 1。
2. **死区门控**：`progress < 0.25` 时归零，否则保持满额。目的在只消掉停车收益，不惩罚正常慢速越障。

两臂都从阶段 C `policy-0900` 续训 400 次，1024 环境、seed 1、T4，其余与阶段 C 相同；开发集 0400，`--split dev --no-video`。

## 结果

| 臂 | 开发集 | `stairs` | 其他地形 | 训练末 falls |
| --- | ---: | --- | --- | ---: |
| 阶段 C | 12/17 | 停在 x≈0.58 m，路线未完成 | `ramp`、`rough` 通过 | 0 |
| 连续门控 | 9/17 | **路线完成**，x=3.856 m，第 488 步（9.76 s）摔倒；首次接触 0.84 s | 只剩 `rough` 通过；`ramp`/`obstacles`/`rubble`/两种摩擦/`ramp-platform` 因 `terrain-stop` 失败 | 0 |
| 死区门控 | 8/17 | **路线完成**，x=3.768 m，第 510 步（10.2 s）摔倒；首次接触 1.116 s | 地形 0/5，`rough` 也失去 | 2 |

训练侧：

| 臂 | 台阶最高档 crossing / failure | 障碍最高档 crossing / failure | 停滞终止 |
| --- | --- | --- | ---: |
| 阶段 C（900 次） | 523 / 1180（2.3） | 632 / 1117（1.8） | 136 |
| 连续门控 | 516 / 925（1.8） | 806 / 643（0.8） | 60 |
| 死区门控 | 497 / 1098（2.2） | 767 / 612（0.8） | 8 |

## 结论

- 门控确实打破了停车：两臂在开发集 `stairs` 都从“停在第一级前”变为**完成整条台阶路线**（x≈3.8 m），首次接触从 1.55 s 提前到 0.84–1.12 s。这是本项目第一次在评估里跑完 120 mm 台阶路线。
- 但两臂都在路线末段摔倒（9.8–10.2 s），并且 `terrain-stop` 行为大面积退化：`ramp`、`obstacles`、`rubble`、两种摩擦和 `ramp-platform` 的停步四足着地/抬脚不合格。连续门控还丢掉了 `rough`。开发集因此跌到 9/17 与 8/17。
- 死区门控没有比连续门控更好地保住慢速越障：它只把停车收益归零，但策略仍在 crossing 中学会了“持续走”，停步时序变差。说明问题不只是停车奖励的幅度，crossing 内的停步/恢复需要单独的训练信号。
- 下一步候选：只对 `stairs`（和 `obstacles`）kind 开门控，避免影响坡面/崎岖；或在门控臂上补 terrain-stop 的专门课程/终止条件。两臂已证明门控方向有效，可作为这些工作的初始化。

## 产物

- 两臂权重、训练日志、开发集 CSV：`go2-519-progress-gate` Release（待发布）。
- 机制代码：`crossing_progress_gate` / `crossing_progress_floor`（PR #520、#521）。
