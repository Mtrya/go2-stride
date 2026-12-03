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
