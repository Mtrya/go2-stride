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

[Issue #63](https://github.com/Mtrya/go2-stride/issues/63) 建议首轮保留现有 MLP、8 帧窗与 56 维 GRU。实际持久状态分别为零、315 个历史观测值和 56 个学习到的状态值，三组 Actor 约有 2.4 万至 2.5 万参数。20 ms 的控制周期下，8 帧窗含当前帧和此前 140 ms。GRU 状态可跨整个回合传递，24 步的训练展开只提供每个采样段内最长约 0.48 s 的反向传播。当前 CPU 数据只表明短训练预算下未得到可比较的三组行走策略，尚无扩大 GRU 或引入辅助任务的直接证据。

| 原方法 | 对 Go2 对照的影响 |
| --- | --- |
| Motion Mamba 2.0 | 为人形动作扩散生成保存固定容量的递推状态与有限缓存，只在接受一段生成动作后提交状态。MuJoCo 的共享控制器也在物理步成功后才保存下一状态。这里沿用状态推进原则，现有在线 Actor 每步直接输出控制动作。 |
| Pleines 等的 Recurrent PPO | 按序列收集和更新，保存起点状态，使用截断反传。Go2 按环境抽取完整的 24 步序列，终止和时限处掩掉旧状态。每轮采样后继续携带历史，更新时复用缓存的序列首状态。优化后起点状态存在陈旧性，先观察序列开头与末尾的 KL、裁剪比例或重算差值，再决定是否增加预热历史。 |
| RMA 与 DreamWaQ | RMA 用近期本体和动作估计教师训练时使用的环境潜变量。DreamWaQ 同时监督机身速度并训练潜变量预测后继观测。两种方法都改变了训练目标和 Actor 可用的内部量。出现明确的状态估计瓶颈后，优先试一个独立的线速度辅助头，并用无辅助头的同宽 GRU 对照。 |
| WMP | 其 GRU 是同时带确定性状态和随机潜变量的世界模型组成部分，低频融合深度与本体，并优化观测重建和潜状态一致性。适合另问预测状态是否改善感知控制。 |

[Motion Mamba 2.0，第 IV 节](https://arxiv.org/html/2611.29897v1) · [Recurrent PPO，第 3 节](https://arxiv.org/pdf/2205.11104) · [RMA](https://arxiv.org/pdf/2107.04034) · [DreamWaQ](https://arxiv.org/pdf/2301.10602) · [WMP，第 IV 节](https://arxiv.org/html/2409.16784)

- **对齐优化步数。** 当前 MLP 打散单步，历史模型打包完整序列，默认 minibatch 2,048 对历史会向下取整为 85 个环境、2,040 个时间点。以 1,024 环境、24 步、4 个 epoch 计算，每轮分别执行 48 和 52 次优化。三组统一用 `minibatch_size = 1536`，历史模型每批 64 条序列，三组每轮均执行 64 次优化。记录实际环境步、训练耗时及学习率变化。
- **核对状态边界。** 现有测试验证同一权重逐步采样与序列展开相符、复位隔离、PPO 参数更新和保存后 MuJoCo 复跑。GPU 短跑再核对完整训练量下的显存、非有限值、每轮 KL 和三组平地前向运动。当前三组收到相同的物理量输入，仅命令限幅，没有使用运行统计白化。若某组出现门饱和或输入尺度异常，先对同一输入做诊断，再决定是否统一更改尺度。 [状态与复位测试](../../tests/test_policy_history.py) · [PPO 序列批次](../../src/go2_stride/rl/ppo.py)
- **按证据扩大试验。** 先用相同随机初始化、奖励和预算取得可持续平地行走的三个检查点，再比较世界 +Y 推力响应、整段摔倒、速度跟踪、越障与推理耗时。如果只观察到 GRU 的长期恢复退化，先在固定参数数目下单独延长展开长度，把梯度可见时段与容量区分开。 [GPU 对照 #28](https://github.com/Mtrya/go2-stride/issues/28)
