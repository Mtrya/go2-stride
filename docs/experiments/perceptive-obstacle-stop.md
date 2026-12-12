# 前视策略的障碍停走课程对照

[#579](https://github.com/Mtrya/go2-stride/issues/579) 检查将离散障碍纳入已有停走课程，能否让 [#570](https://github.com/Mtrya/go2-stride/issues/570) 的前视策略在障碍上停稳，同时保住清障和其他运动能力。起点能完成开发障碍路线，途中停步时四足同时着地仅 6%。主要判据是同一路线原有停步窗口的四足接触、抬脚次数、关节速度和支撑足滑移，并复查清障和 21 项开发能力。 [起点复跑](perceptive-final-consolidation.md) · [事先登记的判据](https://github.com/Mtrya/go2-stride/issues/570#issuecomment-7561322346)

## 配置与复跑

训练用同一 Colab Tesla T4、Python 3.13.18、Genesis 1.5.0 和 PyTorch 2.15.0+cu132，源码为 `03754ee4509c3d850841b6afa38468cbd34d807b`，对应 [障碍课程开关 #576](https://github.com/Mtrya/go2-stride/pull/576)。两组用发布的 `policy-0600.pt`（SHA-256 `51649f1326415eb9ea4e6e24b9ef1e2f6018808697f7f3788acb5d5ebec8a275`）、seed 1、1,024 个环境和实际归档的 `dof_acc = 0.05`。两份配置只差 `terrain.maneuver_obstacles`，已有的动作序列比例为 12%，停步持续 3.5 s。独立选择地形和指令采样轴来自 Xiao 等的训练设置，本轮在进入地形后触发停走序列。 [输入权重](https://github.com/Mtrya/go2-stride/releases/download/go2-570-final/final-570.tar.gz) · [Xiao 等 § V-D](https://arxiv.org/html/2503.10484v1#S5.SS4)

将 [配对实验归档](https://github.com/Mtrya/go2-stride/releases/download/go2-570-final/go2-perceptive-obstacle-stop-pair.tar.gz) 传到干净的 Colab 运行时，并把发布的 `policy-0600.pt` 放到 `/content/go2-570-0600.pt`。取出源码归档、四份配置和两个脚本，依次执行资格检查和正式训练。资格检查每组 52 个环境、8 次更新，动作序列比例设为 100%。正式两组各跑 200 次 PPO 更新并保留第 100 和 200 次权重。

```bash
tar -xzf /content/go2-perceptive-obstacle-stop-pair.tar.gz -C /content \
    ./go2-obstacle-maneuvers-source.tar.gz ./control.toml ./obstacles.toml \
    ./qualify-control.toml ./qualify-obstacles.toml ./setup-and-qualify.sh ./run-obstacle-comparison.sh
bash /content/setup-and-qualify.sh
bash /content/run-obstacle-comparison.sh
```

验收用 Linux 本机 CPU、MuJoCo 4.1.0 和 [#574 的评估器](https://github.com/Mtrya/go2-stride/commit/a1097e925ca506b90f6a7e4840c1a25f9c259dc2)。开发障碍种子为 4919，六块最高 130 mm。回放在 2.30 s 切入 2 s 零指令，再恢复运动指令。四份权重都在 0.99–1.03 s 首次接触障碍。停步表取 `summary.json` 中 `results.obstacles.phases` 的 `terrain-stop` 指标，清障用首次四足越过最后一块远端的时间。

```bash
git switch --detach a1097e925ca506b90f6a7e4840c1a25f9c259dc2
evidence=/path/to/extracted-archive
for arm in control obstacles; do
    for step in 0100 0200; do
        uv run --locked python tools/eval_acceptance.py \
            "$evidence/go2-obstacle-comparison-$arm/policy-$step.pt" \
            "$evidence/replay-$arm-$step" --split dev --no-video
    done
    uv run --locked python tools/eval_acceptance.py \
        "$evidence/go2-obstacle-comparison-$arm/policy-0200.pt" \
        "$evidence/replay-$arm-extras" --split dev --no-video \
        --case stairs-down --case sprint-stop
done
```

## 结果

两组各完成 200 次更新、4,915,200 个环境步次。资格检查的障碍停步步次为对照 0、处理 372。正式训练分别为 0 和 26,590。四份检查点均用保存的权重复跑，四份开发障碍回放都完成路线且无摔倒。

| 组别与更新次 | 四足着地 | 抬脚次数 | 关节速度 RMS（rad/s） | 支撑足滑移 P95（m/s） | 清障时间（s） | 开发集 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 对照 100 | 2% | 10 | 2.283 | 0.356 | 7.74 | 16/21 |
| 处理 100 | 6% | 10 | 1.753 | 0.329 | 8.36 | 15/21 |
| 对照 200 | 2% | 12 | 2.910 | 0.522 | 7.86 | 17/21 |
| 处理 200 | 10% | 12 | 2.119 | 0.478 | 7.58 | 15/21 |

第 200 次处理组比同期对照早 0.28 s 清障，障碍停步的水平速度 RMS 从 0.137 降到 0.124 m/s。它仍有 12 次抬脚，离四足接触 ≥98%、零抬脚和支撑足滑移 P95 ≤0.06 m/s 的停稳判据有差距。它通过了对照第 200 次摔倒的障碍直行子项，但碎块直行仍偏出赛道，四挡冲坡摔倒，低摩擦用例和补充的下台阶速度跟踪也从通过转为失败。两组第 200 次都通过补充的冲刺后停步。

对照第 100 次通过全部四个地形直行子项。归档含这一权重的台阶、碎块侧视录像，录制时的速度 CSV 与固定验收对应回放一致。归档同时保留所有逐项验收结果、身体与足端轨迹、四份正式权重和训练日志。

## 结论

本次单种子配对中，加入障碍停走把第 200 次的四足同时着地从 2% 提高到 10%，并降低了关节速度和支撑足滑移。正式停稳判据和开发能力保留条件均未达到，因此保留原候选，预留集未用于此轮筛选。已有日志确认课程确实提供了停步指令。现有验收轨迹可定位重新抬脚和滑移发生时的接触状态。训练日志只汇报障碍停步指令步次。要检查策略是否见过同类接触状态，还需记录课程内的足端接触和位置。

## 障碍停步位置配对

[#598](https://github.com/Mtrya/go2-stride/issues/598) 检查把停步触发分布移到实际失稳位置，能否保住越障并让策略停稳。发布前视候选 0400 的固定开发用例中，x≈1.20/1.44 m 两次停稳，x≈1.69/1.95 m 两次持续抬脚。 [冻结权重的位置诊断](obstacle-stop-placement.md)

两臂从同一发布前视候选 0400（`c53474fdd13bc56afd36e20f6b30fe5ecad297211f38c44cbb17c449890634e2`）初始化，在同一 Colab Tesla T4 上顺序运行。训练源码为 `519e34ba85d4ae8b26901f409859c151c41e6cf3`，Python 3.13.18、Genesis 1.5.0、PyTorch 2.15.0+cu132。各跑 200 次 PPO 更新，seed 1、1024 环境、24 步 rollout，沿用 12% 地形停走比例和 3.5 s 停步时长。对照从障碍区起点后 0.15 m 触发，处理每回合等概率抽 0.15、0.30、1.04 或 1.30 m。训练日志在开始发零指令时记录机身世界 x 和竖直接触力大于 1 N 的足数。资格检查每臂 104 环境、24 次更新，把停走比例临时设为 100%。

[配对训练及本机回放归档](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-obstacle-stop-course-placement.tar.gz) 提供源码、两份配置和启动脚本。将归档中的 `go2-obstacle-course-source.tar.gz`、`setup.sh`、`launch.sh`、`run.sh`、`control.toml`、`placement.toml` 和两份 `qualify-*.toml` 放在干净 Colab 运行时的 `/content`，将发布起点权重存为 `/content/candidate-0400.pt`。以下命令安装锁定依赖，先核查真实触发，再跑正式配对。

```bash
bash /content/setup.sh
bash /content/launch.sh
```

本机 MuJoCo 4.1.0 使用 `0dde5a003b3613f30be6ab42dd5d8f6fd1e647ba` 的评估器。开发障碍按固定协议在 2.30 s 发零指令，另测 4.10 s 与 4.70 s，只改变接近段时长。采用要求是原障碍停稳且走完路线，两个晚停点至少通过一个，并保留同期对照通过的其余开发项。预留集只给达到这些条件的单一权重。

```bash
git switch --detach 0dde5a003b3613f30be6ab42dd5d8f6fd1e647ba
fixture=/path/to/extracted-archive
for arm in control placement; do
    for step in 0100 0200; do
        weights="$fixture/go2-obstacle-placement-formal-$arm/policy-$step.pt"
        uv run --locked python tools/eval_acceptance.py "$weights" "replay-$arm-$step" --split dev --no-video
        uv run --locked python tools/eval_acceptance.py "$weights" "extras-$arm-$step" --split dev --no-video \
            --case stairs-down --case sprint-stop
        PYTHONPATH=src:. uv run --locked python "$fixture/compare_course_stops.py" \
            "$weights" "delayed-$arm-$step"
    done
done
```

两组各完成 4,915,200 个训练步次，实际运行配置只有障碍停步位置列表不同。处理组在四个位置分别触发 47、41、45、46 次，实际 x 范围为 0.800–0.816、0.950–0.964、1.690–1.704、1.950–1.965 m。对照 141 次集中于 x=0.800–0.816 m。处理组后两档共 91 次，包含 0 至 4 只足支撑的起点。记录的是切入零指令时的接触条件，停稳结果取后续 MuJoCo 回放。

| 权重 | 原停点四足着地 | 抬脚次数 | 关节速度 RMS（rad/s） | 支撑足滑移 P95（m/s） | 晚停 4.10 s / 4.70 s | 开发集 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 对照 100 | 100% | 0 | 0.216 | 0.034 | 失败 / 通过 | 16/21 |
| 处理 100 | 68% | 5 | 1.091 | 0.230 | 通过 / 通过 | 19/21 |
| 对照 200 | 4% | 12 | 2.945 | 0.604 | 失败 / 通过 | 16/21 |
| 处理 200 | 90% | 1 | 0.409 | 0.042 | 失败 / 通过 | 15/21 |

四份权重在原用例均清完障碍路线，晚停列按零指令停稳、完成路线和未摔倒衡量。处理 100 的 4.10 s 晚停从同期对照的 2% 四足着地变为 100%，通过两个晚停窗。处理 200 在该窗降为 66%。其原停点比同期对照减少 11 次抬脚，但四足接触与关节速度仍未达到正式判据。处理 100 较同期对照增加常规台阶、碎块、高速蛇形与四挡冲坡四项，同时失去原障碍。它也未通过补充下台阶。处理 200 增加台阶，失去低摩擦和四挡冲坡。四份检查点均通过补充的冲刺后停步。下台阶只有对照 100 通过。

这个单种子配对确认分布式触发让策略见到后段停步，并在第 100 次权重改善了最难的第一个晚停窗。两个检查点都未同时解决原停步及能力保留，因此保留此前候选，本轮未使用预留集。对照 100 在原停点达标、对照 200 又退化，说明单个停步通过同样不能代替整套能力的同步验收。

## 零指令窗口的前视干预

[#604](https://github.com/Mtrya/go2-stride/issues/604) 检查能否复现旧坡台观察中「仅遮蔽停步前视即可恢复静止」的现象。用原发布 0400 和上节处理 0200（`8afa79890951030d94e13417dab4c8712e186b95586274695e7dabff19a32c8a`）在同一固定开发障碍复跑。两臂在 2.30 s 之前的速度、足端及机身 CSV 相同，入停时的位姿、速度、求解器热启动量、上次动作逐项相同。遮蔽支仅在 2.30–4.30 s 把前视网格填为基座下地面高度，之后恢复真实前视。Linux CPU 与 MuJoCo 4.1.0，评估器提交 `dac13a9dd701acd5811b5e87d14e45db2e6250c3`。 [旧坡台观察 #435](https://github.com/Mtrya/go2-stride/issues/435)

```bash
git switch --detach dac13a9dd701acd5811b5e87d14e45db2e6250c3
fixture=/path/to/extracted-archive
PYTHONPATH=src:. uv run --locked python "$fixture/stop_window_preview.py" \
    /path/to/released/policy-0400.pt /path/to/placement/policy-0200.pt /path/to/new-result
```

| 权重 | 零指令窗前视 | 四足着地 | 抬脚次数 | 关节速度 RMS（rad/s） | 支撑足滑移 P95（m/s） |
| --- | --- | ---: | ---: | ---: | ---: |
| 发布 0400 | 真实 | 84% | 2 | 0.669 | 0.098 |
| 发布 0400 | 遮蔽 | 0% | 11 | 3.732 | 0.530 |
| 处理 0200 | 真实 | 90% | 1 | 0.409 | 0.042 |
| 处理 0200 | 遮蔽 | 86% | 2 | 0.747 | 0.062 |

四条回放都完成路线且没有摔倒，真实前视复跑与各自全套验收的三份 CSV 字节一致。停步窗填平前视使两份权重的着地质量下降，在发布 0400 上尤其明显。当前障碍停步的后续定位保留真实前视，优先核查同一种入停位置下的制动和足端支撑。该结论适用于这个网格替换、两份权重和固定开发障碍。 [完整轨迹与脚本](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-obstacle-stop-window-preview.tar.gz)

## 入停水平速度配对

[#606](https://github.com/Mtrya/go2-stride/issues/606) 检查减小入停水平速度能否让失败的权重恢复停稳。固定开发障碍（seed 4919）、发布 0400、位置处理 0200，以及在原停点通过的对照 0100。三份权重入停前的世界系水平速率依次是 0.547、0.400、0.534 m/s。Linux CPU、MuJoCo 4.1.0，评估器提交 `8a20448a3e0b2a5837d313e8bdada74edee83037`。

在 2.30 s 发出首条零指令时，仅将浮动基座的两个世界系水平速度分量乘以 1、0.5 或 0，一次性修改仿真初值。各支入停前的机身和足端轨迹、位姿、关节速度、上次动作和求解器热启动量相同，首条零指令算出的动作也相同。所有分支全程使用真实前视，按原协议对 2.30–4.30 s 的后半段评分。100% 分支的三份 CSV 分别与此前独立验收逐字节一致。 [原始轨迹、权重摘要和复跑脚本](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-obstacle-braking-pair.tar.gz)

| 权重 | 速度保留 | 四足着地 | 抬脚次数 | 关节速度 RMS（rad/s） | 支撑足滑移 P95（m/s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 发布 0400 | 100% | 84% | 2 | 0.669 | 0.098 |
| 发布 0400 | 50% | 0% | 10 | 2.887 | 0.577 |
| 发布 0400 | 0% | 0% | 10 | 2.955 | 0.663 |
| 处理 0200 | 100% | 90% | 1 | 0.409 | 0.042 |
| 处理 0200 | 50% | 92% | 1 | 0.589 | 0.029 |
| 处理 0200 | 0% | 0% | 2 | 0.116 | 0.003 |
| 对照 0100 | 100% | 100% | 0 | 0.216 | 0.034 |
| 对照 0100 | 50% | 100% | 0 | 0.733 | 0.242 |
| 对照 0100 | 0% | 2% | 10 | 2.484 | 0.493 |

九条回放都完成路线且无摔倒。只有未改速度的对照 0100 通过停稳判据。处理 0200 速度减半时四足着地增加 2 个百分点，但关节速度上升，抬脚次数不变。将其入停速度清零后，两只后足在整个评分窗都未着地，尽管机身水平速度 RMS 已降至 0.009 m/s。对照 0100 减半后保持四足着地，但关节速度和支撑滑移均超限。结果支持下一次定位保留真实前视并优先核查入停的足端支撑条件。结论限于该固定障碍和一次性的速度干预。

从发布候选归档提取 `go2-570-local-rerun/570-rerun/full/policy-0400.pt`。处理 0200 和对照 0100 分别来自上节配对归档的 `go2-obstacle-placement-formal-placement/policy-0200.pt` 和 `go2-obstacle-placement-formal-control/policy-0100.pt`。 [发布候选归档](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-570-local-rerun.tar.gz)

```bash
git switch --detach 8a20448a3e0b2a5837d313e8bdada74edee83037
fixture=/path/to/extracted-archive
PYTHONPATH=src:. uv run --locked python "$fixture/braking_pair.py" \
    /path/to/released/policy-0400.pt /path/to/placement/policy-0200.pt \
    /path/to/control/policy-0100.pt /path/to/new-result
```
