# 流式状态能否改善 Go2 本体控制

后续多轴课程中，GRU 通过 45 mm 台阶并降低恒速前进误差，三种 Actor 均只通过正前进单轴。滑窗在低速指令切换到较高速时曾停在原地，同状态清空历史一次改变了此后的起步。 [多轴训练与变速干预](multiaxis-history-comparison.md)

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

## GPU 同预算对照

[#28](https://github.com/Mtrya/go2-stride/issues/28) 检查在建立持续前进后，流式 GRU 能否在跟踪、横向受扰恢复或开发地形上超过等量级的两种 MLP。三组都只看到 45 维本体和指令输入。继续使用固定的 +0.50 m/s 平地训练指令，同一 Critic、控制量和奖励，从随机权重开始。三组参数量分别是 23,948、25,024 和 23,940。

### 复跑条件

从 [9073414](https://github.com/Mtrya/go2-stride/commit/90734140940acb61511d03b180e169c5a6e6c951) 的锁定环境运行。Colab Tesla T4 使用 Genesis 1.5.0、PyTorch 2.15.0+cu132 和 MuJoCo 4.1.0。每组先做两次独立冒烟更新，再使用种子 1，从零训练 200 次，每次 1,024 个环境、24 个控制步，共 4,915,200 条转移。批次 1,536、每次更新 4 个 epoch，三组各做 64 次梯度更新。MLP 批次打散单步，有历史的两组每批保留 64 段各 24 步的序列。以下命令中的 `run` 指向解压后的复现资产目录，`work` 为新建的输出目录。

```bash
work=$(mktemp -d)
for spec in none:0 window:8 gru:56; do
  mode="${spec%:*}"
  size="${spec#*:}"
  uv run --locked --extra genesis go2-genesis-train --device cuda --seed 1 --num-envs 1024 --rollout-steps 24 --iterations 200 --config "$run/forward.toml" --actor-history "$mode" --history-size "$size" --output "$work/training/$mode"
done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked python "$run/evaluate.py" "$work/training" "$run/schedules" "$PWD/tools" "$work/evaluation"
```

预定在每 50 次更新回放 8 s 的 0.50 m/s 前进。2–7 s 内前向绝对误差中位数 ≤0.15 m/s、四足各有至少两次完整摆动且无摔倒并跑满，记作形成持续行走。第 200 次用于等预算组间比较。变速序列依次为 1 s 停、2.5 s 的 0.30 m/s、3.5 s 的 0.50 m/s、3.5 s 的 0.70 m/s 和 2 s 停。默认序列还包含训练未用的横移和转向组合，作为范围诊断。 [预定协议](https://github.com/Mtrya/go2-stride/issues/28#issuecomment-7402878092)

通过持续行走的第 200 次权重，在同一 8 s 前进序列中分别于 3.0–3.2 s 沿世界 Y 轴施加 −25 N 和 +25 N，按同权重无扰进行配对。恢复定义为撤力后进入 0.10 m/s 的横向速度差带并保持至少 0.50 s。开发地形使用同一条前进序列，含 8° 坡、12／25／45 mm 台阶，以及高度参数为 12／30 mm 的障碍路线。通过要求到达路线终点、无摔倒，台阶和障碍另需核对四足越过末级踏面或末块障碍。该台阶版本的终点在上端平台入口附近。所有权重在同一 CPU 上单线程计时，预热 1,000 步后采样 4,000 步，计入 Actor 前向、状态更新和动作限幅。

### 固定前进与变速

三组分别耗时 268、489 和 526 s，采样的 4,915,200 条转移都属于 0.50 m/s 前进。末 50 次更新的训练前向 RMSE 中位数分别为 0.058、0.064 和 0.039 m/s。MuJoCo 的固定指令速度差缩小，三组前向 RMSE 落在 0.051–0.057 m/s。训练计数及逐帧回放的步数、足端帧数与三个轴的速度 RMSE 已从原始日志和 CSV 复算。

| Actor | 通过持续行走的检查点 | 第 200 次固定前进 RMSE（m/s） | 第 200 次四足摆动（FL／FR／RL／RR） | 变速前向 RMSE（m/s） | 单步中位数／第 95 百分位（µs） |
| --- | ---: | ---: | --- | ---: | ---: |
| 无状态 MLP | 4/4 | 0.057 | 17／17／17／17 | 0.267 | 49.9／65.2 |
| 8 帧滑窗 | 0/4 | 0.051 | 19／19／19／0 | 0.277 | 73.1／90.3 |
| 56 维 GRU | 4/4 | 0.052 | 16／16／16／16 | 0.270 | 87.4／170.6 |

滑窗第 50 次的左后足在判定窗口 251 帧中持续接地，接触期足端水平速度中位数为 0.442 m/s。第 100、150、200 次持续接地的是右后足，第 200 次足端水平速度为 0.351 m/s。对比之下，第 200 次无状态 MLP 与 GRU 的右后足在接触期分别为 0.036 和 0.035 m/s。四次滑窗检查点均未摔倒，单看前向误差会漏掉拖足。延迟在同一台 Colab Intel Xeon 2.00 GHz CPU 上测量。

三组在 0.30／0.50／0.70 m/s 指令的后半段都维持约 0.51–0.54 m/s，末段置零后仍以约 0.49–0.50 m/s 前行。默认序列的前向／横向／偏航 RMSE 分别为 MLP 0.301／0.167／0.252、滑窗 0.306／0.160／0.258、GRU 0.304／0.160／0.261，前两轴单位为 m/s，偏航为 rad/s。单速配方下三组均跑完两条序列，速度变化和停车响应仍弱。

### 横向外力与开发地形

| Actor | 推力（N） | 施力期横向速度差峰值（m/s） | 撤力后速度差峰值（m/s） | 整段横向位移差峰值（m） | 恢复（s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无状态 MLP | −25 | 0.214 | 0.214 | 0.076 | 0.06 |
| 无状态 MLP | +25 | 0.187 | 0.183 | 0.067 | 0.06 |
| 56 维 GRU | −25 | 0.199 | 0.118 | 0.049 | 0.08 |
| 56 维 GRU | +25 | 0.193 | 0.125 | 0.046 | 0.14 |

四条受扰回放在施力前的 150 帧与各自无扰轨迹的横向速度差均为零，全程无摔倒。GRU 撤力后的速度差峰值和整段侧位移差更小，同时进入持续恢复带的时间更长。两个量各自描述恢复曲线的一面。

| Actor | 8° 坡 | 12 mm 台阶 | 25 mm 台阶 | 45 mm 台阶 | 12 mm 障碍 | 30 mm 障碍 |
| --- | --- | --- | --- | --- | --- | --- |
| 无状态 MLP | 通过 | 摔倒 | 停在台阶上 | 摔倒 | 通过 | 停在途中 |
| 56 维 GRU | 通过 | 通过 | 通过 | 停在台阶前 | 通过 | 停在途中 |

GRU 在 12／25 mm 台阶分别于 4.06 和 4.32 s 四足越过末级踏面，两条都跑满 8 s。MLP 在 12 mm 台阶于 3.72 s 摔倒，25 mm 台阶最远至 x 约 0.95 m。45 mm 台阶和 30 mm 障碍两组均未通过。这轮六条路线均为固定开发条件。

滑窗的第 200 次权重另按相同条件做拖足诊断。在 −25／+25 N 下，施力期速度差峰值为 0.223／0.227 m/s，撤力后为 0.253／0.247 m/s，整段横向位移差峰值为 0.108／0.113 m，恢复分别用 0.16／0.36 s，两次均未摔倒。六条开发路线只通过 8° 坡，45 mm 台阶在 5.72 s 摔倒，其他四条未走完。三个 Actor 的全部检查点、原始指令、轨迹及对照录像可以从同一发布获取。 [GPU 对照归档](https://github.com/Mtrya/go2-stride/releases/tag/streaming-actor-gpu-comparison)

### 判断

在这次单种子、单速平地配方下，GRU 与 MLP 都学会持续前进。GRU 多通过两条低台阶，受扰后的最大侧向偏移更小，持续恢复用时更长，CPU 单步耗时也更高。滑窗跟踪固定速度时会持续拖一只后足，扰动和越障数值应结合这一足端行为判断。本轮证据支持保留 GRU 作过低台阶的探索候选。若要据此更换主策略的 Actor，应先在另一训练种子复查低台阶差异，并在学会停走和三轴指令的配方下重验。这些单速训练权重仍缺主交付需要的变速、停步和更难地形能力。 [探索 #9](https://github.com/Mtrya/go2-stride/issues/9) · [主训练 #26](https://github.com/Mtrya/go2-stride/issues/26)

## 独立环境复核：第 200 次固定权重

[Issue #132](https://github.com/Mtrya/go2-stride/issues/132) 从 #28 的发布包独立取得三份第 200 次权重，在 Windows CPU 重新运行固定前进、两种横向推力和 12／25 mm 开发台阶，共 15 条回放。问题是低台阶差异、滑窗拖足和恢复曲线的取舍能否从团队可获取的实际产物复现。本轮保留训练种子 1 的原权重，不增加训练，也不使用最终预留地形。

### 运行条件与复算方法

权重来源为原 GPU 发布，训练版本为 `9073414`；实际评估使用 `6176647`。两版本的 MuJoCo 实现、Menagerie 固定版本与锁文件没有变化；旧权重加载时，后来增加的观测缩放仍为恒等、在线归一化仍关闭。运行环境为 Windows 11、Python 3.13.18、PyTorch 2.15.0 CPU、MuJoCo 4.1.0、NumPy 2.5.5、GLFW 2.11.0，PyTorch 单线程。三份权重的 SHA-256、完整环境和源版本记在发布包 `manifest.json`。

所有条件从第一个控制步起持续给 8 s 的 +0.50 m/s，控制周期为 20 ms，沿用原发布的 `continuous-forward.json`。本轮没有使用前述 CPU 预试验的“停—走—停”序列。台阶为种子 103 的原开发场景：起点 0.65 m、四级、踏面长 0.24 m、宽 2.0 m，末级远缘 1.61 m，路线终点 1.81 m。清障使用固定 Go2 模型中 0.022 m 足球半径，四只足球后缘都严格越过末级远缘时才记首次清障。

独立脚本 `analyze.py` 只读速度、足端 CSV 和评估记录，不导入仿真器或原评分实现。跟踪 RMSE 使用整段实采帧；步态沿用原 `2 < t <= 7 + 1e-8` 谓词，下表三条平地回放均包含 251 帧，提前终止的回放只用已采到的窗口帧。完整摆动按该窗口内“接触→至少一帧离地→再接触”计数；接触平面速度取窗口内相邻两帧都接触时，足球心世界 XY 位移除以实际时间差的中位数。该定义允许一帧离地，与后续实验的其他持续离地判据分别解释。

推力为 3.0–3.2 s 的世界 Y 方向 ±25 N，恢复仍要求机身系横向速度差进入 0.10 m/s 带内并维持 0.50 s。六组各有 150 帧施力前配对，横向速度和世界 Y 位置差都为零。独立恢复计算与仓库现有评分器的共有字段差均小于 `1e-12`。CSV 可复算倾角、路线和清障；机身接触导致的摔倒仍以真实评估器的检测记录为依据，未把速度 CSV 当作完整接触日志。

### 结果与录像判读

| Actor | 前向 RMSE（m/s） | 完整摆动 FL／FR／RL／RR | RR 接触帧 / 251 | RR 接触平面速度中位数（m/s） |
| --- | ---: | --- | ---: | ---: |
| 无状态 MLP | 0.056862 | 17／17／17／17 | 166 | 0.035618 |
| 8 帧滑窗 | 0.050820 | 19／19／19／0 | 251 | 0.351145 |
| 56 维 GRU | 0.052447 | 16／16／16／16 | 156 | 0.034631 |

![固定前进的四足接触与实测速度](assets/streaming-independent-contact.png)

逐帧查看平地 2–3 s 的足部运动及整段抽帧，滑窗有一只后足在机身前进时持续贴地；足名由 CSV 确认为 RR。其小前向 RMSE 同时伴随 RR 零次完整摆动和约 0.351 m/s 的接触平面运动。MLP 与 GRU 的接触时序则有两组对角足交替，四足都存在完整离地与落地。代表录像保留 960×540 分辨率、25 fps；13 段录像重跑产生的速度 CSV 与本轮对应无录像评估逐字节相同。

| Actor | 12 mm 台阶 | 25 mm 台阶 | −25／+25 N 最大侧位移差（m） | −25／+25 N 恢复时间（s） |
| --- | --- | --- | --- | --- |
| 无状态 MLP | 3.72 s 摔倒，未清障 | 8 s 存活，未清障 | 0.076477／0.067439 | 0.06／0.06 |
| 8 帧滑窗 | 8 s 存活，未清障 | 8 s 存活，未清障 | 0.108374／0.113044 | 0.16／0.36 |
| 56 维 GRU | 4.06 s 四足清障，跑满 | 4.32 s 四足清障，跑满 | 0.049347／0.046101 | 0.08／0.14 |

两条 GRU 台阶轨迹都在侧界内到达路线终点并存活到 8 s，录像中登阶后仍有交替落脚；MLP 的 12 mm 录像在终止前出现前部下俯，25 mm 和滑窗的两条回放未走完。六条推力回放都跑满且无摔倒。

15 条回放与原发布相比，存活时长、检测到的摔倒、完整摆动次数、路线结果和清障时刻全部相同，逐帧接触标签没有变化。跨环境最大足球坐标差约 0.081 mm，最大机身坐标差约 0.0148 mm；该数值差未改变上述判断。

### 复跑与结论边界

[独立复核发布](https://github.com/Mtrya/go2-stride/releases/tag/streaming-actor-independent-review) 的 `reproduction.zip` 含三份原权重、原指令、运行与独立复算脚本；`results.zip` 含本轮完整轨迹、指标、场景、哈希、图表与 13 段录像。在该评估版本的仓库根目录执行以下命令，`run` 指一个新的工作目录。运行环境按仓库锁文件配置。

```bash
gh release download streaming-actor-independent-review --repo Mtrya/go2-stride --dir "$run" --pattern reproduction.zip --pattern results.zip
uv run --locked python -m zipfile -e "$run/reproduction.zip" "$run/reproduction"
uv run --locked python -m zipfile -e "$run/results.zip" "$run/published"
uv run --locked python "$run/reproduction/run.py" "$run/reproduction/training" "$run/reproduction/continuous-forward.json" "$run/rerun"
uv run --locked python "$run/reproduction/analyze.py" "$run/rerun/evaluation" "$run/published/evaluation" --output "$run/rerun/analysis.json"
```

本轮复现了已发布固定权重的低台阶差异、滑窗拖足及 GRU 侧位移更小但持续恢复更慢的取舍，支持保留原探索候选判断。它增加的是独立运行环境的证据，仍只有一个训练种子；未检验第二个种子，也没有重验变速、停步、三轴输入或最终预留地形。因此主策略的结构选择仍需在具备这些控制能力的配方上验证，主交付继续由 #26／#27 跟进。

## 第二训练种子：同配方复核台阶与抗扰差异

[Issue #158](https://github.com/Mtrya/go2-stride/issues/158) 回答 [Issue #132](https://github.com/Mtrya/go2-stride/issues/132) 与 [探索 #9](https://github.com/Mtrya/go2-stride/issues/9) 明确留下的开放问题：[#28 的 GPU 对照](https://github.com/Mtrya/go2-stride/releases/tag/streaming-actor-gpu-comparison) 与 #132 的独立复跑都只包含训练种子 1，#132 复现的是同一份权重在另一环境下的行为，并未检验初始化是否改变结论。#9 要求在主策略按同配方选结构前，先用另一个种子复核台阶差异。本轮把训练种子换成 2，其余设置全部固定。

### 问题与判据

只把 `--seed 1` 改为 `--seed 2`，用同一评估脚本逐项判定（见 #158）：

1. qualification 是否仍为无状态 MLP 4/4、8 帧滑窗 0/4（持续拖足）、GRU 4/4；
2. **主要判据**：GRU 是否仍在 12／25 mm 台阶上比 MLP 多通过（路线完成、摔倒、完成步数）；
3. ±25 N 横向推力下，GRU 的整段横向位移差峰值是否仍小于 MLP，而恢复时间是否仍不总优于 MLP；
4. 三臂单步延迟的顺序是否保持（同一 CPU、同一控制周期）；
5. 固定 +0.5 m/s 配方下的行走质量（速度 RMSE、摔倒）是否因种子出现实质变化。

判据 2 决定「保留 GRU 作过低台阶探索候选」这一判断是否仍被支持。结论限定在单一固定前进指令配方、单一新增种子，不推断到全向主策略或主交付验收。

### 运行配置

- 源码固定为 [`9073414`](https://github.com/Mtrya/go2-stride/commit/90734140940acb61511d03b180e169c5a6e6c951)（`streaming-actor-gpu-comparison` 发布包的 `reproduction.tar.gz`），沿用 `forward.toml`、`evaluate.py`、`verify-results.py`、`report.py`、`schedules/` 与生成场景。不改配方、门槛、网络结构或评估判据，也不改仓库内 skill。
- 训练环境：Windows 11、RTX 5060 Ti 8 GB、CUDA 13.2 / sm_120、Genesis 1.5.0、PyTorch `2.15.0+cu132`（[#140](https://github.com/Mtrya/go2-stride/issues/140) 留下的 `cuda-torch` 覆盖层）、MuJoCo 4.1.0。基线 seed 1 在 Colab Tesla T4 上完成；两者是同一 CUDA 运行时但不同 GPU，这是记录到的唯一环境差异，评估侧统一用项目 CPU torch、单线程。
- 三臂各 1,024 环境 × 24 步 × 200 次更新 = 4,915,200 条转移，固定 +0.5 m/s 前进指令：

```bash
for spec in none:0 window:8 gru:56; do
  mode="${spec%:*}"; size="${spec#*:}"
  python -m go2_stride.genesis.train --device cuda --seed 2 \
    --num-envs 1024 --rollout-steps 24 --config forward.toml \
    --actor-history "$mode" --history-size "$size" \
    --iterations 200 --output "training/$mode"
done
```

- 每臂另做两次独立冒烟更新，`verify-results.py` 从 `training.jsonl`、`config.json`、足端 CSV 和速度 CSV 复算配置一致性、转移计数、原始轨迹 RMSE 与计时样本数；`report.py` 复算步态接触与分段速度读数。
- seed 1／seed 2 的逐项对照由 `compare_streaming_seeds.py` 只读两份 `evaluation/summary.json` 生成 `seed-comparison.json`，`verdict_seed2.py` 再按上述五条判据输出「复现／不重现」的显式判定；两者不重跑训练或仿真。全部权重、日志、评估产物、对照 JSON 与脚本见本轮发布包，其 `manifest.json` 记录 SHA-256 与实际命令。

### 结果

三臂训练都完成 200 次更新、各做两次独立冒烟更新，`evaluate.py`、`verify-results.py`、`report.py` 与两份对照脚本全部跑完。`verify-results.py` 从 `training.jsonl`、`config.json` 和原始 CSV 复算配置一致性、转移计数、采样指令、足端帧数与三个轴的速度 RMSE，输出 `Matched configurations, sampled commands, rollout counts, and raw-trace RMSE verified`。seed 1／seed 2 的判定由 `compare_streaming_seeds.py` 只读两份 `evaluation/summary.json` 抽取字段、`verdict_seed2.py` 按五条判据给出显式结论，两者都不重跑训练或仿真。

本轮 post 流程曾两次失效：第一次两个并发流程互相移走对方的评估输出目录，使 `evaluate.py` 读 `gru/qualification.json` 报 `FileNotFoundError`；第二次脚本在后台运行期间被并发写入，bash 读到未闭合引号（`unexpected EOF`）。两次污染产物都整体归档、未进入结论。最终在独占工作目录用互斥锁干净重跑一次，`POST_EXIT=0`，下表数据全部来自该次运行。

| 判据 | seed 1 | seed 2 | 判定 |
| --- | --- | --- | --- |
| qualification 合格检查点（共 4） | MLP 4／滑窗 0／GRU 4 | MLP 3／滑窗 1／GRU 4 | 4／0／4 未严格复现 |
| **GRU 相对 MLP 多通过的 12／25 mm 台阶条数** | **2** | **0** | **主要判据：优势不复现** |
| ±25 N 下 GRU 峰值侧移小于 MLP | 是，0.049／0.046 vs 0.076／0.067 m | 是，0.055／0.039 vs 0.070／0.210 m | 复现 |
| GRU 恢复时间不总优于 MLP | 是，0.08／0.14 vs 0.06／0.06 s | 否，0.10／0.08 vs 0.22／0.34 s | 不复现 |
| 单步延迟顺序 none < window < gru | 49.9／73.1／87.4 µs | 64.8／84.5／99.8 µs | 顺序保持；CPU 主机不同，绝对值不可直接比 |
| 固定前进行走质量 | 三臂跑满、无摔倒 | 三臂跑满 500 步、无摔倒 | 无实质变化 |

**台阶**：seed 2 的 12 mm 台阶上 MLP 与 GRU 都跑满 8 s 并四足越过末级踏面（MLP 4.08 s、GRU 4.06 s）；25 mm 台阶上 MLP 停在 x≈0.89 m、GRU 在 1.80 s 摔倒，两者都未通过。seed 1 里 GRU 多通过的两条台阶，seed 2 一条变成共同通过、一条变成共同失败，且失败方式由「停在台阶上」变为摔倒。其余开发地形：8° 坡与 12 mm 障碍两臂都通过；45 mm 台阶两臂都未通过（GRU 在 1.78 s 摔倒）；30 mm 障碍 MLP 在 2.66 s 摔倒，GRU 跑满 8 s 但未到路线终点（x≈2.19 m）。

**步态**：seed 2 的滑窗在第 150／200 次仍是左后足零次完整摆动、接触期足端水平滑速中位数约 0.50 m/s；但第 100 次四足各有至少两次摆动而通过判据。MLP 第 100 次也出现单足拖足（左后足仅 1 次完整摆动、滑速 0.31 m/s），这是 seed 2 新增的检查点失败。GRU 四个检查点全部合格。可见「4／0／4」不是稳定的种子无关结论，拖足在滑窗末段仍可复现。

**抗扰与行走**：四组 ±25 N 回放都在施力前 150 帧与各自无扰轨迹的横向速度差为零、全程无摔倒。GRU 的整段横向位移差峰值仍更小，但 seed 2 的 MLP 恢复时间明显变长（0.22／0.34 s），使「GRU 恢复更慢」的取舍方向反转。固定 +0.5 m/s 的 default 回放三臂前向 RMSE 为 0.286（MLP）／0.313（滑窗）／0.294（GRU）m/s，与 seed 1 的 0.301／0.306／0.304 同量级；变速与停走序列同样跑满且无摔倒，单速配方下三组仍不响应停车。

### 结论

#9 与 #132 要求的「先用另一个训练种子复核台阶差异」得到的是**负结果**：seed 1 的 GRU 低台阶优势依赖训练种子，seed 2 里 GRU 相对 MLP 的额外通过条数由 2 降为 0，25 mm 台阶还出现 GRU 摔倒。因此「保留 GRU 作过低台阶的探索候选」只能作为单种子观察，不能作为更换主策略 Actor 结构的依据；抗扰峰值侧移更小这一项虽复现，恢复时间的取舍方向却反转，同样不支持把 GRU 判为整体更优。延迟顺序保持，但两次测量在不同 CPU 主机上完成，只有相对顺序可比较。

本结论限定在单一固定 +0.5 m/s 前进指令配方、单一新增训练种子、同一套开发地形与评分门槛。它不否定 #28／#132 在原权重上的观测，也不推断到全向主策略或主交付验收。后续若要按 #9 的意图选结构，应在具备变速、停步与三轴指令能力的配方上用多个训练种子重新比较，并同时复核足端拖足与摔倒方式；主交付继续由 [#26](https://github.com/Mtrya/go2-stride/issues/26)／[#27](https://github.com/Mtrya/go2-stride/issues/27) 跟进。 [探索 #9](https://github.com/Mtrya/go2-stride/issues/9) · [Issue #158](https://github.com/Mtrya/go2-stride/issues/158) · [本轮发布](https://github.com/Mtrya/go2-stride/releases/tag/streaming-actor-second-seed)

### 复跑与产物

[`streaming-actor-second-seed`](https://github.com/Mtrya/go2-stride/releases/tag/streaming-actor-second-seed) 的 `results.tar.gz` 含三臂权重、`config.json`、`training.jsonl`、训练与评估日志、`evaluation/` 全量 CSV／JSON、smoke 产物、`verify.log`、`report.txt`、`verdict.txt`、`seed-comparison.json`、seed 1 评估摘要、复跑脚本与 `manifest.json`（216 个文件的 SHA-256 与实际命令）。`evaluation/scenes/*/assets/*.obj` 是 `evaluate.py` 通过 `generate_terrain` 可再生的地形网格，为避免体积未打包；从发布包取 `reproduction/` 中的脚本、`schedules/` 与 `forward.toml`，按上文运行配置段的命令即可复跑。
