# 前视核心 v2 训练

前视感知核心策略 v2 从零训练，首次同时启用高度指令课程（#477）、连续能量/关节加速度与上行高度放宽（#484）、停滞终止（#488）以及延长的地形停步窗口（#479）。配方见 [configs/perceptive-v2-stage-a.toml](../../configs/perceptive-v2-stage-a.toml) 与 [configs/perceptive-v2-stage-b.toml](../../configs/perceptive-v2-stage-b.toml)。

## 阶段 A（1024 × 1000）

- 架构：16×10 = 160 点前视高程 + CNN 编码器，`sagittal_augmentation`，站立目标 0.315 m，速度上限 2.8 m/s，高度范围 `[0.16, 0.32]`。
- 奖励：极简核心项；`diagonal_contact = 0.0`、`mechanical_power = 0.01`、`dof_acc = 0.05`、`sprint_base_height_upward_only = true`、`hip_pos = 0.40`。
- 课程与终止：高度课程初始带 0.295–0.32 m、阈值 0.03 m；`stall_termination_s = 2.5`；`maneuver_stop_s = 3.5`。
- 阶段 A 指令 `[-0.6, 1.2] m/s`、地形 15–70 mm、25% 下行、无 maneuver。

开发集 0600/0800/1000 = 2/17、3/17、4/17；`policy-1000` 通过 `stand`、`walk-and-trot`、`running-stop`、`push-left`，作为阶段 B 的初始化（SHA-256 `492037ac93be…`）。

阶段 A 的关键观察：

- 平速度 0.3–1.2 m/s 指令实测 0.35–1.15，0.1/0.2 仍接近站立；站高约 0.333–0.341 m。
- 高度课程只从 0.295 晋级到 0.275，随后窗口误差约 0.047 m，高于默认 0.03 阈值；平测 0.18–0.31 m 指令仍站在约 0.34 m。阶段 B 因此把 `promotion_error_m` 放宽到 0.05 m，让更低的高度带得到暴露。

产物：[go2-490-stage-a](https://github.com/Mtrya/go2-stride/releases/tag/go2-490-stage-a)。

## 阶段 B（1024 × 1800）

从阶段 A 的 `policy-1000` 续训：全速 `[-1.0, 2.8]`、120/130 mm、25% 下行、Miki 高程噪声、`maneuver_fraction = 0.12`、台阶/障碍各一半固定最高档；高度课程阈值 0.05 m。逐检查点评开发集，择优发布。

（阶段 B 结果待补）
