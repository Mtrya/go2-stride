# 纯本体极简奖励分阶段训练

纯本体核心策略（#472）使用与 #463 相同的极简奖励与新一代 `main` 控制底座，从零训练。Actor 只使用遥控指令、IMU、关节位置/速度和上一动作，不使用任何前视高度输入；Critic 仍可使用地形真值。

阶段 A 的配方 [configs/proprio-stage-a.toml](../../configs/proprio-stage-a.toml)：

- 控制：`nominal_joint_pos_rad = [0, 0.72, -1.42] * 4`、`standing_height_target_m = 0.315`、`forward_speed_limit_m_s = 2.8`、`base_height_range_m = [0.16, 0.32]`。
- 奖励：`tracking_linear = 2.0`、`tracking_yaw = 1.0`、`foot_air_time = 0.4`、`hip_pos = 0.40`、`stand_still = 0.8`、`feet_stumble = 0.25`、`upright = 0.5`、`action_rate = 0.01`、`torque = 0.01`、`fall = 2.0`，`sagittal_augmentation` 开启；无前视 CNN、无额外微操项。
- 阶段 A 指令 `[-0.6, 1.2] m/s`，地形 15–70 mm、25% 下行、`maneuver_fraction = 0`；1024 环境 × 1000 次，T4，seed 1。

## 阶段 A 结果

训练末次 reward 2.329、falls 1、速度 RMSE 0.196/0.107/0.296。开发集逐检查点：

| 0100 | 0200 | 0300 | 0400 | 0500 | 0600 | 0700 | 0800 | 0900 | **1000** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0/17 | 1/17 | 0/17 | 0/17 | 2/17 | 2/17 | 1/17 | 2/17 | 1/17 | **3/17** |

最终检查点 `policy-1000` 通过 `stand`、`ramp`、`high-friction`，补充项 `ramp-platform` 通过；`stairs`/`obstacles`、`speed-change`、`push`、`height` 等仍失败。各检查点开发集报告见 [go2-472-stage-a](https://github.com/Mtrya/go2-stride/releases/tag/go2-472-stage-a) 的 `proprio-a-dev-small.tar.gz`。

## 能力画像（policy-1000）

- 平地低速严重超调：0.1/0.2/0.4/0.6 m/s 指令实测 0.209/0.353/0.543/0.697；1.2 指令实测 1.033。
- 倒走缺失：−0.3 至 −1.0 m/s 实测均约 0。
- 高速崩溃：1.6/2.0/2.4/2.8 m/s 实测 0.886/0.269/0.187/0.000，2.8 时 base z 跌到 0.181 m，未摔倒。
- 高度只有轻微响应：0.18–0.31 m 指令实测 0.295–0.299 m。
- 接触步态：所有速度的对角支撑为 0；四足同时着地比例在 0.4/0.9/1.2/2.0 m/s 分别是 0.225/0.215/0.215/0.400。
- 补充诊断：`stairs-down` 失败于 `descent/vx_rmse` 与结束站立，`sprint-stop` 失败于 walk/trot/run 跟踪与 running foot cycles。
- 三视角录像交独立视觉判读：0.4 m/s 是蹲伏四拍拖步（脚尖刮地、后足外展）；1.2 m/s 是干净、对称的对角小跑；2.0 m/s 退化成连续砸地/跳跃，左右对称变差。

## 结论与下一步

阶段 A 是从零训练的初始化基线，不是可部署策略；它的价值是给阶段 B 一个能稳定站立、在 1.2 m/s 跑出干净对角小跑的起点。阶段 B（全速度 `[-1.0, 2.8]`、地形拉到 120/130 mm、`maneuver_fraction = 0.12`、1500–2000 次）应结合 #477 的高度指令课程、#483 的停滞/刷存活分修正、#484 的机械功率与关节加速度项一起做，不再单独叠短程补丁。

## 产物

- 权重、训练日志与配方：[go2-472-stage-a](https://github.com/Mtrya/go2-stride/releases/tag/go2-472-stage-a)，`policy-1000.pt` SHA-256 `51660983d594806b1bcab4f32b7eb2e346d8c29b05dbee5eedd34041e8ec424d`
- 开发集原始 CSV：同一 Release 的 `proprio-a-dev-small.tar.gz`
- `stairs-down` / `sprint-stop`：`proprio-a-extra.tar.gz`
- 三视角录像：`front/side/rear-{0.4,1.2,2}.mp4`
