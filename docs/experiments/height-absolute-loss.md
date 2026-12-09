# 绝对误差高度项

[#494](https://github.com/Mtrya/go2-stride/issues/494) 的方案 1 建议把高度平方误差换成归一化/指数/高斯跟踪项，让大误差处也有稳定梯度；[#496](https://github.com/Mtrya/go2-stride/issues/496) 已证明单纯提高 `base_height`（6/12）不会产生蹲起。本实验检验绝对误差项：`base_height × |h - h_target|`。

## 方法

- `VelocityTrackingConfig` 新增 `base_height_loss: "square" | "absolute"`，默认 `square` 保持既有行为；`absolute` 使用绝对误差。
- 从 [go2-490-stage-b](https://github.com/Mtrya/go2-stride/releases/tag/go2-490-stage-b) 的 `policy-1800.pt` 续训 600 次：`base_height = 6.0`、`base_height_loss = "absolute"`，其余与 `configs/perceptive-v2-stage-b.toml` 逐项一致（[configs/perceptive-v2-height-abs6.toml](../../configs/perceptive-v2-height-abs6.toml)）。
- 对照是现成的 [H6](height-reward-ablation-v2.md)：同权重、平方项、同初始化、同预算。

## 结果（abs6）

训练 1024 环境 × 600 次，T4，1,600 s；末次 reward 2.131、falls 1、vx/vy/yaw RMSE 0.271/0.096/0.212；高度课程下界到 0.16 m，窗口误差 0.0505。

- 开发集 0200/0400/0600 = 6/17、1/17、**9/17**；0600 通过 `stand`、两组停步、`walk-and-trot`、`running-stop`、`speed-change`、`ramp`、`push-left`、`high-friction`，补充 `ramp-platform`。
- 高度行为明显改变：四档探针 0.18/0.24/0.27/0.31 m 实测 0.243/0.247/0.250/0.254 m，固定站高从 H6 的 0.35 m 降到约 0.25 m。
- `height` 用例只剩 `crouch`（0.16 m，RMSE 0.0825）与 `low-walk`（0.18 m，RMSE 0.0912）失败；`rise`（0.0224）与 `rise-while-walking`（0.27 m，**0.0090**）通过。也就是说，绝对误差项让策略对高于约 0.24 m 的目标产生了清晰的条件响应，但低蹲没有下去。
- 0.4 m/s 步态进一步变差：对角支撑 15.5/14.5%、四足着地 62.5%、摆动离地 18.6 mm（H6 为 16/15%、57.5%、20.8 mm）；1.2/2.0 m/s 仍可。

解释：绝对误差的最优固定站高是目标分布的中位数（约 0.24 m），所以策略先落在中位数；高于中位数的目标靠“站起来一点”就能减小误差，低目标则需要主动下蹲并承担稳定性代价。

## abs20

为区分“权重不够”与“低蹲被稳定性阻挡”，另跑 `base_height = 20.0`、其余相同：

- 训练末次 reward 1.695、falls 2、vx RMSE 0.305；高度窗口误差降到 **0.0261 m**。
- 四档探针 0.18/0.24/0.27/0.31 m 实测 **0.210/0.241/0.263/0.308 m**，四档都在 3 cm 内，是首次出现的完整高度条件响应。
- `height` 用例仍差 1 cm 量级：`crouch`（0.16 m）RMSE 0.0429、`low-walk` 0.0485，`rise` 0.0172、`rise-while-walking` 0.0065 通过。
- 代价很大：开发集 0600/0400/0200 = **6/17**、4/17、4/17；0.4 m/s 对角支撑 13.0/13.5%、四足着地 58.5%、摆动离地 20.1 mm。

## 结论

绝对误差项与更高权重确实能把高度误差压到 3 cm 内，但代价是开发集从 H6 的 11/17 掉到 6/17、0.4 m/s 更拖。这与 [#503](https://github.com/Mtrya/go2-stride/issues/503) 的根因一致：高度目标目前在所有环境（含 120 mm 台阶、130 mm 障碍、2.8 m/s 冲刺）全范围均匀采样，81.25% 的环境失去 `nominal_height`，越障与高速放宽被静默关闭；权重越高，策略越被迫在常规行走里压机身。先修 #503 的正交采样与停步过渡，再在同一机制下重跑高度能力，而不是继续加权重。
