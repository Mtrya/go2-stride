# 高度激励受控消融 v2

[#494](https://github.com/Mtrya/go2-stride/issues/494) 观察到高度课程能扩带但策略不跟踪高度，[#496](https://github.com/Mtrya/go2-stride/issues/496) 用两个受控续训检验“提高高度项权重能否在保持低速步态的前提下换来蹲起”。

## 方法

从 [go2-490-stage-b](https://github.com/Mtrya/go2-stride/releases/tag/go2-490-stage-b) 的 `policy-1800.pt` 续训 600 次，唯一变量是 `base_height`：

| 臂 | 配置 | `base_height` | 其余 |
| --- | --- | ---: | --- |
| H6 | [configs/perceptive-v2-height-h6.toml](../../configs/perceptive-v2-height-h6.toml) | 6.0 | 与 `perceptive-v2-stage-b.toml` 逐项相同 |
| H12 | [configs/perceptive-v2-height-h12.toml](../../configs/perceptive-v2-height-h12.toml) | 12.0 | 同上 |

1024 环境、seed 1、T4。每臂评开发集、0.18/0.24/0.27/0.31 m 四档站高探针、0.4/1.2/2.0 m/s 接触统计，并对最优检查点录三视角录像交独立视觉判读。

## 判据

- `height` 用例 RMSE ≤ 0.035 m，四档站高单调且误差缩小；
- 0.4 m/s 保持对角小跑，不退化回四拍爬行（接触统计 + 视觉判读）；
- 开发集通过数相对 `policy-1800` 的 7/17 不显著下降。

## H6（`base_height = 6.0`）

`policy-0400` 开发集 **11/17**，是目前开发集最好成绩（阶段 G 为 10/17）：

- 通过 `stand`、`stop-after-lateral`、`stop-after-yaw`、`walk-and-trot`、`running-stop`、`speed-change`、`six-directions`、`ramp`、`push-left`、`low-friction`、`high-friction`；补充项 `ramp-platform` 通过。
- 失败：`height`（四段全失败）、`stairs`、`obstacles`、`rough`（right-oblique）、`rubble`、`push-forward`、`extreme`。补充诊断 `sprint-stop` 通过，`stairs-down` 只差 `descent/vx_rmse`。
- 高度并未改善：0.18/0.24/0.27/0.31 m 指令实测 0.316/0.330/0.338/0.348 m，比初始化 `policy-1800`（0.286–0.297）更高；`base_height = 6.0` 没有换来蹲起。
- 0.4 m/s 步态变差：对角支撑 16.0/15.0%、四足着地 57.5%、摆动离地 20.8 mm（初始化 20.5/21.0%、49.5%、24.9 mm）。0.9/1.2 m/s 仍是对角交替。独立视觉判读：0.4 m/s 是贴地拖步，1.2 m/s 干净对称，2.0 m/s 是低腾空高频碎步。
- 训练末次 reward 2.471、falls 1、vx RMSE 0.274（初始化 0.314）。

## H12（`base_height = 12.0`）

（待补）
