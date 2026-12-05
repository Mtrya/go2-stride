# 80 mm 地形的前视编码与首触前足端变化

[#351](https://github.com/Mtrya/go2-stride/issues/351) 检查从随机权重训练的策略，能否学会用前视高度提前改变落脚，以及该变化是否帮助越障。[#327](existing-forward-height-80mm.md) 的既有浅地形续训权重在这两条 80 mm 路线上，遮蔽探针后首触前的足端竖直差小于 0.7 mm。Miki 等先独立处理高程信息，再与本体信息融合。本轮用 [#342](forward-height-exploration-80mm.md#独立高度编码入口) 引入的独立探针编码器检验这种输入方式。 [Miki 等，补充材料 S6](https://arxiv.org/html/2201.08117#S6)

## 训练和对照

两组在同一台 Colab Tesla T4 上使用 [训练与评估源码 `431fe88`](https://github.com/Mtrya/go2-stride/commit/431fe8864cc913f1ea9002e986ab5def50f78861)、Genesis World 1.5.0、PyTorch 2.15.0+cu132 和同一 80 mm 课程。各用种子 1，从零训练 300 次，每次 1,024 个环境 × 24 步，共 7,372,800 条转移。两组使用相同的指令分布、归一化、控制和 PPO 设置。Actor 主干为 256／128／64，均无历史。本体组的 Actor 和 Critic 输入为 45／60 维。前视组的 Actor 把 12 个高度读数经 16／8 维编码后与本体观测拼接，Critic 也多收到这 12 个高度值，输入为 72 维。组间比较覆盖这两套完整配置。首触前的动作归因来自同一前视权重内的遮蔽干预。

用 MuJoCo 4.1.0 评估第 150 和第 300 次权重。[台阶和离散障碍](forward-height-exploration-80mm.md)沿用 #297 的 8,589,934,603／8,589,934,607 种子。每次以同一站姿起跑，停 0.60 s、以 +0.50 m/s 前进 6.40 s、停 1.00 s。前视权重按真实探针、同一物理场景的平地读数遮蔽和真实平地分别回放。本体权重在相同三类场景回放。另将真实前视分支每一帧可见凸起的观测保持原本体量和上一动作，只替换当前探针，求 12 个关节目标的均方根差。

闭环首触前窗口从开始前进到两条配对回放较早的障碍接触或记录终点，严格排除该时刻。比较前足球心相对机身在世界 Z 轴和 X 轴上的投影，并查 50 Hz 的落地时刻。障碍接触按 2 ms 物理步检测。四足通过末缘、在侧界内到达路线终点且全程未摔倒才算通过。

## 首触前变化

表中关节差为有可见凸起的帧上，同状态 12 关节目标 RMS 的中位数和最大值。足端差取两只前足较大值，每行比较同一前视权重的真实和遮蔽探针。

| 更新次数 | 场景 | 可见帧数 | 关节差中位数／最大值（mrad） | 最大前足 Z／X 差（mm） | 首触真实／遮蔽（s） |
| ---: | --- | ---: | ---: | ---: | ---: |
| 150 | 台阶 | 36 | 48.1／125.0 | 36.5／44.0 | 2.028／1.880 |
| 150 | 障碍 | 38 | 27.6／79.3 | 27.2／39.0 | 1.874／1.854 |
| 300 | 台阶 | 40 | 41.1／119.4 | 28.9／32.6 | 2.082／2.074 |
| 300 | 障碍 | 36 | 30.8／53.3 | 39.0／35.7 | 2.038／1.914 |

四对回放的首次障碍接触都由右前足发生。第 300 次台阶对照中，真实探针的左前足在 1.82 s 落地，遮蔽分支在 1.80 s 落地。障碍场景的最后一对首触前落地时刻，真实探针的左右前足均比遮蔽早一拍（20 ms）。这些最大轨迹差包含摆动时机和位置的共同变化。真实平地对照也出现了前足轨迹差，第 300 次台阶和障碍的最大竖直差分别为 28.9 和 39.0 mm。本体权重在两条地形与平地的首触前前足差都小于 `1e-9` mm，落地采样相同。[第 150 次轨迹图](https://github.com/Mtrya/go2-stride/releases/download/encoded-forward-probe-80mm-t4/pre-contact-0150.png) · [第 300 次轨迹图](https://github.com/Mtrya/go2-stride/releases/download/encoded-forward-probe-80mm-t4/pre-contact-0300.png)

## 越障

| 更新次数 | 场景 | 机身到达的最大 X，真实／遮蔽／本体（m） | 结果 |
| ---: | --- | ---: | --- |
| 150 | 台阶 | 0.77／0.87／0.81 | 三组均未完成，遮蔽摔倒 |
| 150 | 障碍 | 1.40／0.96／0.86 | 三组均未完成，均未摔倒 |
| 300 | 台阶 | 2.26／0.82／1.04 | 真实探针在 7.00 s 到终点、7.02 s 四足清障；遮蔽和本体停在途中 |
| 300 | 障碍 | 1.64／1.58／0.91 | 三组均未完成，均未摔倒 |

第 300 次时，Genesis 日志累计记录前视／本体各 458／85 次 80 mm 台阶课程通过、3／0 次 80 mm 离散障碍课程通过。障碍当前最高级分配为 83／7 个环境，两个训练过程中出现的实际难度暴露随各自的通过情况变化。独立脚本从 MuJoCo 的 XML 和原始 CSV 复算了侧界与终点、四足后缘清障、最远位置和前足差值。[训练日志、四份权重、逐帧轨迹和数值核验](https://github.com/Mtrya/go2-stride/releases/tag/encoded-forward-probe-80mm-t4)

台阶两段录像为第 300 次权重的同场景、同指令回放。渲染同时导出的机身和足端 CSV 与原评分回放逐字节一致。 [真实探针](https://github.com/Mtrya/go2-stride/releases/download/encoded-forward-probe-80mm-t4/stairs-full.mp4) · [遮蔽探针](https://github.com/Mtrya/go2-stride/releases/download/encoded-forward-probe-80mm-t4/stairs-masked.mp4)

遮蔽当前探针立即会改变同一个 Actor 的动作，同一权重的闭环回放也在碰到障碍前改变了足端轨迹。第 300 次权重在这条台阶路线从真实读数获得了通过收益，而两条离散障碍回放的差异仍未带来清障。这一观察来自单种子、固定指令和各一条探索路线。两组 Critic 输入不同，组间数据无法单独估计高度编码器对训练速度或成功率的贡献。

## 复跑

在上述源码版本根目录，从发布下载并解压 `evidence.tar.gz` 和 `reproduction.tar.gz` 到同一个新目录 `run`。训练可使用下方命令，回放直接读取发布的两组检查点。

```bash
for arm in blind forward; do
  uv run --locked --extra genesis go2-genesis-train --device cuda --config "$run/$arm.toml" --output "$run/retrained/$arm"
done
for mark in 0150 0300; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/src:$PWD/tools" \
    uv run --locked python "$run/reproduction/compare.py" \
    "$run/blind/training/policy-$mark.pt" "$run/forward/training/policy-$mark.pt" "$run/rerun-$mark"
done
python "$run/reproduction/audit.py" "$run"
```

## 独立 CPU 与相邻几何

#354 从发布版使用相同第 300 次检查点，在独立的 Colab Intel Xeon 2.20 GHz CPU 上以 PyTorch 单线程复跑。源码、MuJoCo 4.1.0、初始状态、指令、80 mm 高度和遮蔽方式沿用上文。复跑原台阶与障碍，并按预先记录的条件改动两种踏面长度或两个障碍布局。原两条路线的场景 XML 和模型 XML 与首次评估逐字节一致。 [预定几何变体](https://github.com/Mtrya/go2-stride/issues/354)

| 场景 | 可见帧数 | 最大同状态关节差（mrad） | 首触前最大前足 Z／X 差（mm） | 最大机身 X，真实／遮蔽／本体（m） | 真实探针通过 |
| --- | ---: | ---: | ---: | ---: | --- |
| 台阶，0.24 m（原） | 40 | 119.4 | 28.9／32.6 | 2.26／0.82／1.04 | 7.02 s 四足清障 |
| 台阶，0.22 m | 40 | 119.7 | 28.8／34.1 | 1.86／0.82／0.87 | 未清障 |
| 台阶，0.26 m | 40 | 118.5 | 28.9／32.6 | 1.97／0.82／1.18 | 未清障 |
| 障碍，种子 8,589,934,607（原） | 36 | 53.3 | 39.0／35.7 | 1.61／1.58／0.91 | 未清障 |
| 障碍，种子 8,589,934,609 | 39 | 66.2 | 30.6／34.7 | 1.18／1.28／1.06 | 未清障 |
| 障碍，种子 8,589,934,611 | 33 | 38.1 | 41.6／37.8 | 1.35／1.14／1.22 | 未清障 |

原两条路线共六次回放复现了首次碰撞时刻、清障、路线通过和摔倒判定。跨 CPU 的首触前足球心坐标差均小于 0.8 µm。原障碍真实探针分支在接触后的最大足球心坐标差达到 236 mm，仍未越过最后障碍。十八次回放仅 0.22 m 踏面的本体分支摔倒。遮蔽和本体分支在六条路线均未清障。[逐帧数据、配置和独立复算脚本](https://github.com/Mtrya/go2-stride/releases/tag/encoded-forward-probe-geometry-cpu)

前视导致的首触前差异在六条路线都可测。真实探针在两种新踏面上走得更远，左后足球后缘沿路线最远仍离末级远缘约 0.25／0.29 m，末帧左后足球心高度约 0.25 m。末级踏面高 0.32 m。障碍种子 8,589,934,609 上，遮蔽分支走得比真实探针更远。固定权重的 80 mm 台阶通过收益已经跨运行时复现，其通过范围在本轮限于原 0.24 m 踏面。

从独立复跑发布解出 `evidence.tar.gz` 到新目录 `variant`，并把 `audit.py` 下载到该目录。沿用上节从训练发布解出的 `run`，在同一源码版本根目录复跑。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/src:$PWD/tools" \
  uv run --locked python "$variant/reproduction/geometry.py" \
  "$run/blind/training/policy-0300.pt" "$run/forward/training/policy-0300.pt" "$variant/rerun"
python "$variant/audit.py" "$variant/results" "$run/compare-0300"
```
