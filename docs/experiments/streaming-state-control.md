# 流式状态能否改善 Go2 本体控制

[Issue #9](https://github.com/Mtrya/go2-stride/issues/9) 比较相同 45 维本体观测下的逐步 MLP、8 帧滑窗 MLP 和 56 维 GRU。先核对三组的训练与部署行为、平地跟踪和单步开销，再在可稳定行走的检查点上比较受扰恢复与越障。

Motion Mamba 2.0 区分候选预测和随物理时间推进的历史更新。Go2 按每个实际控制步推进一次 Actor 历史，复位时清空。第一轮选 GRU 检验可续接状态本身的作用。三组 Actor 参数量接近，Critic、输入、动作边界、奖励和物理模型相同。滑窗只保留最近 8 帧，GRU 用固定长度向量记录从复位以来的连续状态。 [Huang 等，第 IV–V 节](https://arxiv.org/html/2611.29897v1)

PPO 采样每轮保留各环境序列的首状态，更新时以时间顺序展开 24 个控制步，在每个 episode 边界屏蔽前一段历史。优势和价值目标沿用原有逻辑，时限截断继续用终止前的观测估值。MuJoCo 的评估和遥控都复用同一步 Actor 更新，在实际物理步成功后保存新状态。序列首状态取自采样时的权重，PPO 更新不从更早的 episode 起点重算该状态。 [Pleines 等，第三节](https://arxiv.org/abs/2205.11104)

| Actor | 参数量 | 每步保留的数据 |
| --- | ---: | --- |
| MLP | 23,948 | 无 |
| 滑窗 MLP | 25,024 | 7 帧历史观测，下一步附加当前帧 |
| GRU | 23,940 | 56 维隐状态 |

CPU 试训使用种子 1，每组 64 个环境、100 次 PPO 更新、每轮 24 步，共 153,600 条转移。训练指令保持 0.5 m/s 前进，用同一条无扰与横向受扰的指令序列复放。下列命令复训全部三组。

```bash
for spec in none:0 window:8 gru:56; do
  mode="${spec%:*}"
  size="${spec#*:}"
  uv run --locked --extra genesis go2-genesis-train --device cpu --seed 1 --num-envs 64 --rollout-steps 24 --iterations 100 --config configs/flat-ground-forward.toml --actor-history "$mode" --history-size "$size" --output "/tmp/go2-history-$mode"
done
```

`--lateral-push 3.0 0.2 25` 在仿真时间 3.0–3.2 s 对机身质心施加世界坐标系 +Y 方向的 25 N 力。无扰对照使用相同初姿、权重和指令，省略该参数。

## CPU 对照结果

三组使用 [74f073e](https://github.com/Mtrya/go2-stride/commit/74f073e414a2b3b7add8abd67c5d9eb1b8bbe18f) 从零训练。MuJoCo 先给 1 s 零指令、再给 6 s 前向 0.5 m/s、最后给 1 s 零指令。表中前向误差覆盖每组实采时段。单步延迟在 Ryzen 7 8845HS 的单个 PyTorch CPU 线程上测量，使用相同的 4,000 帧输入并去掉前 1,000 帧预热。计时包含 Actor 前向、状态更新和动作限幅。

| Actor | 平地存活时间 | 最终前向位置 | 前向 RMSE | 单步耗时中位数 / 第 95 百分位 |
| --- | ---: | ---: | ---: | ---: |
| MLP | 0.60 s，摔倒 | 0.254 m | 0.465 m/s | 18.8 / 25.4 µs |
| 滑窗 MLP | 8.00 s | 0.089 m | 0.434 m/s | 24.3 / 38.1 µs |
| GRU | 8.00 s | 0.195 m | 0.441 m/s | 29.3 / 51.8 µs |

改用从第一步就前进的序列，MLP 在 0.54 s 摔倒，滑窗和 GRU 的前向 RMSE 分别为 0.490 和 0.484 m/s。三个检查点在低坡、低台阶和低障碍回放中都未走到地形起点。当前样本预算下缺少持续行走的策略，因此行走过程中的扰动恢复和越障效果仍无法比较。

用已经会走的平地权重另做外力校准。两次回放的前 150 个采样完全一致，施力期间的横向速度绝对峰值从 0.104 升到 0.282 m/s，两次均无摔倒。状态推进与复位测试、三组训练入口和扰动入口已跑通。 [流式 CPU 试训归档](https://github.com/Mtrya/go2-stride/releases/tag/streaming-policy-cpu-pilot)

## 扰动恢复评分校准

[Issue #46](https://github.com/Mtrya/go2-stride/issues/46) 用平地 `retain-forward/policy-0200.pt` 在 Ubuntu 的 MuJoCo 4.1.0 独立复跑。3.0–3.2 s 沿世界 +Y 施加 25 N，施力前 150 帧的横向速度和位置差均为零。施力窗口的同帧机身横向速度差峰值为 0.219 m/s，整段世界坐标 Y 位置差峰值为 0.078 m。撤力后 0.14 s 首次进入 0.10 m/s 的速度差阈值，并维持至少 0.50 s。零力对照全程的两项偏差均为零，首个撤力后采样在 0.02 s。两种回放均无摔倒。这组数据校准了评分入口，三种策略的比较由 #28 跟进。 [平地权重](https://github.com/Mtrya/go2-stride/releases/tag/flat-ground-walking) · [复跑命令](../../tools/README.md#score-lateral-push-recovery) · [实际复跑 CI](https://github.com/Mtrya/go2-stride/actions/runs/47102657732)

## GPU 对照前的状态与优化审查

三组 GPU 对照的论文依据、PPO 序列批次以及状态边界检查见 [流式控制的状态与优化审查](../research/streaming-control/state-and-optimization-review.md)。
