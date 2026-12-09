# 自适应前进速度课程与固定高速命令对照（#549）

对应 Issue：[#549](https://github.com/Mtrya/go2-stride/issues/549)（依据 [#548](https://github.com/Mtrya/go2-stride/issues/548) 与 [#536](https://github.com/Mtrya/go2-stride/issues/536) 审计）

## 问题与判据

#548 的极速探针显示：2.8 m/s 命令下 #542 策略实测 2.35 m/s，把命令抬到 3.5 m/s 也只到 2.48 m/s，最长连续离地始终为 1 个 0.02 s 采样。本实验检验两个问题：

1. 在训练中把前进命令前沿从 2.0 m/s 逐步抬到 3.5 m/s（按顶档跟踪误差升档），能否让策略跑得更快并出现持续飞行相？
2. 如果只是固定要求 3.5 m/s、不加课程，结果是否相同？

判据：至少一个检查点在 MuJoCo 上实测 vx ≥ 2.8 m/s 且最长连续离地 ≥ 0.10 s（5 个连续 0.02 s 采样）、不摔倒；开发集 17 项不低于 #542 的 13/17。两臂使用同一检查点、环境数、种子和预算，只有命令范围是否随课程变化不同。

## 做法

- 基线权重：#542 `go2-542-dofacc-low/policy-0400.pt`，SHA-256 `1a0833418f9dbe17a347312f67bc0b49f87005d5837fd8e011e9f478599874d5`。
- 自适应臂：`configs/perceptive-v2-stage-c-speed-curriculum.toml`。课程从 2.0 m/s 起、步长 0.2、上限 3.5；每 10 次更新统计平地、非地形、名义高度、非终止样本中最高一档（`vx > high - 0.4`）的前向 RMSE，低于 0.30 m/s 或相对上一窗口改善 10% 时升档。其余同 #542。
- 对照臂：`configs/perceptive-v2-stage-c-speed-fixed35.toml`。命令范围固定 `[-1.0, 3.5]`，控制上限 3.5，不加课程；其余同 #542。
- 训练：1024 envs、seed 1、400 次更新、每 100 存点；Colab T4，Genesis 1.5.0。
- 评估：开发集 `tools/eval_acceptance.py --split dev --no-video`；极速探针 `tools/probe_top_speed.py --speeds 2.8 3.0 3.2 3.5 --allow-above-limit` 在 0200/0400 上记录实测 vx、腾空占比与最长连续离地。`--allow-above-limit` 只用于诊断，不进入验收。
- 复跑：

  ```
  .venv/bin/python -m go2_stride.genesis.train --device cuda \
      --config configs/perceptive-v2-stage-c-speed-curriculum.toml \
      --init-policy runs/v2c-dofacc-low/policy-0400.pt \
      --iterations 400 --seed 1 --output runs/v2c-speed-curriculum
  ```

  对照臂把配置换成 `configs/perceptive-v2-stage-c-speed-fixed35.toml`、输出换成 `runs/v2c-speed-fixed35`。

## 结果

### 自适应臂

课程轨迹：2.0 → 2.2（第 11 次）→ 2.4（21）→ 2.6（31）→ 2.8（61）→ 3.0（131），之后停在 3.0；末窗口顶档 RMSE 0.648（第 131 次升档时为 0.490，之后未再改善）。

| 检查点 | 2.8 命令 | 3.0 | 3.2 | 3.5 |
| --- | --- | --- | --- | --- |
| 0200 vx / 最长离地 | 2.383 / 0.02 s | 2.419 / 0.02 s | 2.417 / 0.02 s | 摔倒 |
| 0400 vx / 最长离地 | 2.381 / 0.02 s | **2.425 / 0.02 s** | 2.428 / 0.02 s | 摔倒 |

相对 #542 在 2.8 命令下的 2.355 m/s，3.0 命令只多约 0.07 m/s；所有档位最长连续离地仍是 1 个 0.02 s 采样，没有飞行相。#542 在 3.5 命令下不摔，本臂两个检查点都摔。

开发集 **11/17**（#542 为 13/17），失败 `height`、`low-friction`、`high-friction`（摔倒）、`obstacles`、`rough`、`stairs`；相比 #542 丢了 `rough` 与 `high-friction`，地形组 2/5。

### 固定 3.5 m/s 对照臂

训练 400 次，末次整体 vx RMSE 0.287、falls 1。

| 检查点 | 2.8 命令 | 3.0 | 3.2 | 3.5 |
| --- | --- | --- | --- | --- |
| 0200 vx / 最长离地 | 2.327 / 0.02 s | 2.368 / 0.02 s | 2.401 / 0.02 s | 2.435 / 0.02 s |
| 0400 vx / 最长离地 | 2.281 / 0.02 s | 2.322 / 0.02 s | 2.352 / 0.02 s | 2.372 / 0.02 s |

开发集 **11/17**，失败 `height`、`stairs`、`obstacles`、`rough`、`rubble`、`push-forward`；通过 `low-friction` 与 `high-friction`，但丢了 #542 的 `rubble` 和 `push-forward`。

### 两臂对照

- 两臂都没有达到“实测 ≥2.8 m/s 且最长连续离地 ≥0.10 s”的判据；所有档位最长离地都是 0.02 s。
- 自适应臂把命令前沿推到 3.0，0400 在 3.0 命令下实测 2.425 m/s；固定臂在 3.5 命令下实测 2.372 m/s，比 #542 在 3.5 命令下的 2.482 m/s 还慢。
- 两臂开发集都从 #542 的 13/17 掉到 11/17，但掉项不同：自适应臂丢 `rough` 与 `high-friction`（后者摔倒），固定臂丢 `rubble` 与 `push-forward`。单种子下这 2 项可能含噪声，但自适应臂的 `high-friction` 摔倒与固定臂的速度回退是明确的行为变化。

## 结论

1. **提高命令压力不能产生奔跑步态**：自适应课程（到 3.0 m/s）和固定 3.5 m/s 命令在 400 次内都把实际速度限制在约 2.4 m/s，没有出现持续飞行相；固定臂甚至比 #542 更慢。结合 #548 的足端时序（5 Hz、约 40% 支撑相、步幅约 0.50 m 封顶），速度平台更像是步态/步幅的解，而非命令上限或关节能力。
2. **代价**：两臂都让开发集从 13/17 掉到 11/17，说明在当前奖励下继续把训练分布推向更高速度会牺牲地形鲁棒性。该结果不支持把“抬高命令范围”作为主交付的高速方案。
3. **下一步**：直接激励持续飞行相（#554），在保持 #542 命令范围的前提下检验能否用较小代价改变步态；若仍无飞行相，再考虑步频观测/奖励或更长预算。

## 产物

- 自适应臂：`assets/speed-curriculum/adaptive-dev.json`、`adaptive-top-0200.json`、`adaptive-top-0400.json`；权重、训练日志、开发集与探针原始输出：[go2-549-speed-curriculum](https://github.com/Mtrya/go2-stride/releases/tag/go2-549-speed-curriculum)。
- 固定臂：`assets/speed-curriculum/fixed-dev.json`、`fixed-top-0200.json`、`fixed-top-0400.json`；权重、训练日志与探针原始输出：[go2-549-speed-fixed35](https://github.com/Mtrya/go2-stride/releases/tag/go2-549-speed-fixed35)。
