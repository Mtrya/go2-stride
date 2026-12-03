# 两种单向初始化的平地换向对照

[#59](https://github.com/Mtrya/go2-stride/issues/59) 比较固定前进与固定后退两种初始化，检验单一策略能否保留行走并学会双向换向与停步。两份专家权重在之前独立学出了对应步态，发布时都在相反方向指令下继续原来的运动。 [前进权重](https://github.com/Mtrya/go2-stride/releases/tag/flat-ground-walking) · [后退权重](https://github.com/Mtrya/go2-stride/releases/tag/flat-ground-fixed-reverse)

## 配置与判据

同一份本体 Actor、Critic、关节控制设置和 PPO 参数。同一版训练源码 [e23e346](https://github.com/Mtrya/go2-stride/commit/e23e346eeed4368bfb55cd8a6d9fde4a882cd1d8) 在同一台 Colab T4 上顺序运行。两组初始化均加载完整检查点，包括 Actor、Critic 与动作分布，从新的 PPO 优化器继续训练。每 2 s 重新抽取纵向指令，有 60% 概率在 ±0.5 m/s 间均匀取值，40% 为零。横移和偏航指令均为零。Margolis 等把指令范围按学习进度扩开，本轮先限制动作任务的维度，单独检查纵向换向。 [Margolis 等，第 III-C 节](https://www.roboticsproceedings.org/rss18/p022.pdf#page=4)

```bash
for arm in forward reverse; do
  uv run --locked --extra genesis go2-genesis-train --device cuda --seed 1 --num-envs 1024 --rollout-steps 24 --iterations 200 --config configs/flat-ground-direction-switch.toml --init-policy "$weights/$arm.pt" --output "/tmp/go2-switch-$arm"
done
```

MuJoCo 在同一平地用两条镜像指令回放。均从 1 s 零指令开始，依次运动 3 s、停 2 s、反向运动 3 s、再停 2 s。运动指令为 ±0.4 m/s，评估使用各段后半程。运动段前向绝对误差中位数须不超过 0.15 m/s，横向速度和偏航速率的绝对值中位数上限分别为 0.10 m/s 和 0.20 rad/s。停步段的平移速度范数和偏航绝对速率中位数上限为 0.08 m/s 和 0.10 rad/s。两条均须完整跑完且无摔倒。另记录直接换向序列。所有回放仅用开发平地。

## 结果与取舍

两组使用 Genesis 1.5.0、PyTorch 2.15.0+cu132，各收集 4,915,200 条转移。前进组实采 1,470,613 步前进、1,478,786 步后退、1,965,801 步零指令。后退组分别为 1,470,900、1,478,700 和 1,965,600 步。两组接近预设的 30% 前进、30% 后退和 40% 停步。

| 第 200 次检查点 | 先前进序列的前进 / 后退实测中位数 | 先后退序列的后退 / 前进实测中位数 | 四个稳态停步段中最大的平移速度中位数 |
| --- | ---: | ---: | ---: |
| 前进初始化 | −0.0003 / +0.0004 m/s | +0.0001 / −0.0005 m/s | 0.0011 m/s |
| 后退初始化 | +0.0009 / −0.0005 m/s | −0.0408 / +0.0008 m/s | 0.0225 m/s |

两个起点在各自方向原有约 0.51 或 −0.56 m/s 的速度。续训后的八个检查点均通过两条序列的所有停步段，未通过运动段。第 200 次前进初始化权重在两条序列的首个运动段后半程均为 75/75 个控制样本四足接触地面。录像显示机身低伏，纵向指令改变时依然维持支撑。后退初始化权重在先后退序列中仍有明显的交替接触，但速度只达到 −0.0408 m/s，放在先前进序列后半段则接近原地。两组直接反向序列都未追上运动指令。

两种初始化都没有给同一套采样和奖励带来可用的方向切换。第 200 次更新的训练前向 RMSE 分别为 0.222 和 0.217 m/s，与按设计分布保持零速度的名义 RMSE 0.224 m/s 接近，说明停滞在训练统计和 MuJoCo 确定性回放中均可见。本轮固定了零指令占比、移动指令幅值分布与奖励，因此证据不能区分三个因素的作用。可据此优先设计保住现有步态的单因素对照。 [指令课程调研](../research/curriculum/terrain-and-command-curricula.md) · [权重、训练计数、速度与足端轨迹、录像](https://github.com/Mtrya/go2-stride/releases/tag/flat-ground-direction-switch)
