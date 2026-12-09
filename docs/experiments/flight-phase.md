# 条件飞行相奖励的 400 次诊断（#554）

对应 Issue：[#554](https://github.com/Mtrya/go2-stride/issues/554)。诊断代码在已关闭的 PR [#557](https://github.com/Mtrya/go2-stride/pull/557)（分支 `exp/554-flight-phase`，提交 `628bf87`），按 [#554 的方向纠偏](https://github.com/Mtrya/go2-stride/issues/554#issuecomment-7548564869) **不并入 main**。

## 问题与判据

#548 与 #549 显示：2.8 m/s 命令下策略实测约 2.35 m/s，课程推到 3.0 m/s 也只到 2.43 m/s，最长连续离地始终 1 个 0.02 s 采样；足端时序是 5 Hz、约 40% 支撑相的小跑。本诊断只回答一个问题：**给“四足持续离地 ≥0.06 s”的条件奖励，能否在 400 次续训内把平地极速探针的持续飞行相做出来？**

判据：2.8 命令下最长连续离地 ≥0.10 s、实测 vx ≥2.5 m/s；开发集记录但不设通过门槛。该实验按方向纠偏只作诊断，不作为主线配方候选。

## 做法

- 起点：#542 `go2-542-dofacc-low/policy-0400.pt`，SHA-256 `1a0833418f9dbe17a347312f67bc0b49f87005d5837fd8e011e9f478599874d5`。
- 奖励：`FlightPhaseTracker` 在四足同时离地且存在运动指令时累计连续离地步数；超过 0.06 s 后每步给 0.5 奖励，落地或失去指令即清零。其余奖励、观测、控制、地形、课程不变。
- 配方：`configs/perceptive-v2-stage-c-flight-phase.toml`，命令范围保持 `[-1.0, 2.8]`。
- 训练：1024 envs、seed 1、400 次更新、每 100 存点；Colab T4、Genesis 1.5.0。
- 评估：开发集 `tools/eval_acceptance.py --split dev --no-video`；极速探针 `tools/probe_top_speed.py --speeds 2.8 3.0 3.2 3.5 --allow-above-limit` 在 0200/0400 上记录实测 vx 与最长连续离地。

## 结果

训练末次整体 vx RMSE 0.169、falls 0、reward 2.572。训练日志里的最长连续离地为 **0.14 s**，累计奖励步数 1637；按 400 次 × 24,576 转移估算约为总步数的 0.017%，且第 6 次更新就出现，之后很稀疏。

| 检查点 | 2.8 命令 | 3.0 | 3.2 | 3.5 |
| --- | --- | --- | --- | --- |
| 0200 vx / 最长离地 | 摔倒 | 2.424 / 0.02 s | 2.473 / 0.02 s | 2.498 / 0.02 s |
| 0400 vx / 最长离地 | 2.339 / 0.02 s | 2.386 / 0.02 s | 2.439 / 0.02 s | 2.487 / 0.02 s |

平地上的最长连续离地仍是 1 个 0.02 s 采样，没有持续飞行相；速度与 #542 的 2.35–2.48 m/s 同一水平。

开发集 **11/17**，失败 `height`（只剩 `low-walk`）、`stairs`（`terrain-stop`）、`obstacles`、`rubble`、`push-forward`、`low-friction`；`rough` 与 `high-friction` 通过。相比 #542 的 13/17 丢了 `rubble` 与 `push-forward`。

## 结论

1. **条件飞行奖励没有迁移到平地步态**：训练日志里的 0.14 s 最长离地是稀疏事件（约 0.017% 步数，首次出现在第 6 次更新），更像地形下落/障碍处的瞬时离地；平地的 2.8–3.5 命令探针仍只有 0.02 s 单帧离地。
2. **代价**：开发集从 13/17 掉到 11/17，丢 `rubble` 与 `push-forward`。没有证据支持把条件飞行奖励作为主线配方。
3. 该结果与方向纠偏一致：真正的瓶颈更可能是动作硬裁剪（`joint_targets_*` 把动作裁到 `[-1, 1]`，`action_scale_rad=0.50` 时关节摆幅上限 ±0.50 rad）、高速段未放宽的 `upright`，以及 400 次续训 + 约 12% 高速样本的相变势垒。后续 3.0+ m/s 专项应走物理瓶颈解绑路线，不再加条件飞行奖励。

## 产物

- 诊断代码：[PR #557](https://github.com/Mtrya/go2-stride/pull/557)（关闭未合并，提交 `628bf87`）。
- 证据：`assets/flight-phase/dev-0400.json`、`top-0200.json`、`top-0400.json`；权重、训练日志与探针原始输出见 Release `go2-554-flight-diagnostic`。
- 复跑：在 `exp/554-flight-phase` 分支上运行 `configs/perceptive-v2-stage-c-flight-phase.toml`，起点与命令同上。
