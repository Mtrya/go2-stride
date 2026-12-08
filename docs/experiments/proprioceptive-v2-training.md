# 纯本体核心 v2 训练

纯本体核心策略 v2 从零训练，配方与前视核心 v2 对齐但不含前视高程输入，首次同时启用高度指令课程（#477）、连续能量/关节加速度与上行高度放宽（#484）、停滞终止（#488）以及延长的地形停步窗口（#479）。配方见 [configs/proprio-v2-stage-a.toml](../../configs/proprio-v2-stage-a.toml) 与 [configs/proprio-v2-stage-b.toml](../../configs/proprio-v2-stage-b.toml)。

## 阶段 A（1024 × 1000）

- 架构：无前视高程输入；`sagittal_augmentation`、站立目标 0.315 m、速度上限 2.8 m/s、高度范围 `[0.16, 0.32]`。
- 奖励：极简核心项；`diagonal_contact = 0.0`、`mechanical_power = 0.01`、`dof_acc = 0.05`、`sprint_base_height_upward_only = true`、`hip_pos = 0.40`。
- 课程与终止：高度课程初始带 0.295–0.32 m、阈值 0.05 m；`stall_termination_s = 2.5`；`maneuver_stop_s = 3.5`。
- 指令 `[-0.6, 1.2] m/s`、地形 15–70 mm、25% 下行、无 maneuver。

训练末次 reward 2.334、falls 1、vx/vy/yaw RMSE 0.190/0.109/0.283。开发集 0600/0800/1000 均为核心 **1/17**（`stand`）；0800/1000 另通过补充项 `extreme`、`ramp-platform`，0600 只通过 `extreme`。

阶段 A 的关键观察：

- `walk-and-trot` 与 `running-stop` 都报 `diagonal_trot`。平地步态探针（0.4/0.9/1.2 m/s）对角支撑均为 **0.000**，腾空 4.5–7.0%，四足着地 19.5–23.5%，摆动离地 56–72 mm：它没有学出对角小跑，而是带腾空的弹跳步态。同配方的前视线在 1000 次时是干净对角小跑，这是两条线目前最明显的差异。
- 高度探针（目标 0.18/0.24/0.27/0.31 m）实测 0.289/0.289/0.289/0.290 m，不跟随目标；课程下界已扩到 0.16 m，窗口误差 0.078 m，说明这条线也没有形成高度条件响应。
- 速度探针：0.1/0.2 m/s 指令实测 0.000/0.003（接近站立），0.3–0.6 m/s 过冲约 +0.04，1.0/1.2 m/s 欠冲 −0.06/−0.10；站高随速度从 0.298 m 升到 0.353 m。
- 失败项集中在横移/倒走 RMSE、`ramp`/`rough`/`push-left`/`low-friction` 摔倒与地形跟踪。

产物：[go2-491-stage-a](https://github.com/Mtrya/go2-stride/releases/tag/go2-491-stage-a)。

## 阶段 B（1024 × 1800）

从阶段 A 的 `policy-1000` 续训：全速 `[-1.0, 2.8]`、120/130 mm、25% 下行、Miki 高程噪声、`maneuver_fraction = 0.12`、台阶/障碍各一半固定最高档；高度课程阈值 0.05 m。逐检查点评开发集，择优发布。

（阶段 B 结果待补）
