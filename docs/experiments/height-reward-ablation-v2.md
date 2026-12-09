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

`policy-0400` 开发集 **8/17**，不如 H6：

- 0200/0400/0600 = 6/17、8/17、6/17；0400 通过 `six-directions`、`ramp`、`push-left`，但没有 `speed-change`、`low-friction`、`high-friction`。
- 高度：0400 在四档指令下实测 0.281/0.286/0.290/0.295 m（14 mm 响应），0600 为 0.293/0.304/0.311/0.334 m（41 mm 响应）；低目标仍差 0.10 m，`height` 用例失败。
- 0.4 m/s 步态接近初始化：对角支撑 20.0/20.0%、四足着地 52.0%、摆动离地 23.3 mm。0.9–2.0 m/s 保持对角交替。
- 训练末次 reward 2.424、falls 0、vx RMSE 0.292；课程下界到 0.175 m，窗口误差 0.061。

## 结论

- 高度权重 6.0 与 12.0 都没有换来可用蹲起：四档站高要么整体抬高（H6 0400 为 0.316–0.348 m），要么保持约 0.29 m（H12 0400），低目标误差仍在 0.10 m 量级。提高权重不是高度控制的解。
- H6 0400 的 11/17 是本项目目前最好的开发集成绩，但它是“高度权重 6.0”的副作用：平地速度精度提升、坡面与两种摩擦地形通过，代价是 0.4 m/s 四足着地从 49.5% 升到 57.5%、摆动离地从 24.9 mm 降到 20.8 mm，视觉判读为贴地拖步。它保留为 v2 候选交给独立验收，不直接替换 `go2-demo`。
- H12 既没有改善高度，也丢失了 H6 的坡面/摩擦地形收益，开发集回落到 8/17。
- 下一步按 #494 的方案 2 转入解耦的高度方案（只在蹲起/站立样本上加强高度项，或单独的高度条件模块），不再在主策略上继续加 `base_height`。
