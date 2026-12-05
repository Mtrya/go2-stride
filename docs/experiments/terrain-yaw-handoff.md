# 原地偏航候选的同状态接手复跑

[#241](https://github.com/Mtrya/go2-stride/issues/241) 检查两个已经发布的 Actor 能否从共同基础策略的状态开始纯偏航，并和基础策略的随后停步衔接。#225 全层第 250 步权重在原平地通过右转运动段，#233 教师第 500 步权重通过完整左转路线。根据 Ross 等关于前序动作改变后续状态分布的分析，以站姿、前进和后退三种前缀重复对比。 [#225](terrain-backward-fit.md) · [#233](terrain-reverse-stop-distill.md) · [Ross 等](https://proceedings.mlr.press/v15/ross11a.html)

## 配置与复跑

Ubuntu CPU、锁定 MuJoCo 4.1.0、20 ms 控制周期。基础策略为 #235 回标学生叠加。所有组用同一策略执行站姿，或者 1 s 起步静止、6 s 的 ±0.50 m/s 行进及 1 s 静止。六秒偏航指令为 ±0.25、±0.40 rad/s，前后和横向指令为零。试验组仅在这六秒切换权重，末尾 1 s 归零均交回基础策略；对照全程使用基础策略。开发平地，无训练。候选需在同方向同幅值的至少两个起点通过原运动和停止门槛，且偏航实测中位数与命令同向、至少达到一半请求幅值。

从 #235 使用的来源获取 `terrain.pt` 与 `reverse.pt`，从 #225 取 `full/policy-0250.pt` 命名为 `turn-right.pt`，从 #233 取 `teacher-stop/policy-0500.pt` 命名为 `turn-left.pt`。将四份权重与归档内四个 Python 文件放在同一目录。 [#235 记录](terrain-reverse-action-blend.md) · [#225 权重](https://github.com/Mtrya/go2-stride/releases/tag/terrain-backward-fit-cpu) · [#233 权重](https://github.com/Mtrya/go2-stride/releases/tag/terrain-reverse-stop-distill-cpu) · [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47450496872)

```bash
git switch --detach 73e11a2d7a9d8e3e6adf421a121f6de5f320ce87
fixture=/path/to/fixture
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c weights-sha256.txt)
uv run --locked python "$fixture/run.py" "$fixture" "$scratch/result"
```

## 结果

云端作业 88 项测试通过、15 项跳过。36 条回放全部跑完且无摔倒。每条路线在接手前的 50 或 400 个控制步中，三组的机身与足端 CSV 逐项相同。复算了六秒偏航的跟踪、摆足，以及交回原策略后的停步。各组末段均通过停步。

| 动作来源 | 右转 −0.40 | 右转 −0.25 | 左转 +0.25 | 左转 +0.40 | 首秒停步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 基础策略 | 0/3 | 0/3 | 3/3 | 1/3 | 12/12 |
| 右转候选 | 3/3 | 0/3 | 0/3 | 0/3 | 12/12 |
| 左转候选 | 0/3 | 0/3 | 3/3 | 3/3 | 12/12 |

表内偏航通过数同时要求原运动评分、随后停步，以及实测偏航中位数同向且达到请求幅值的一半。−0.40 rad/s 时，基础策略三条的实测中位数为 −0.014 至 −0.015 rad/s，右后足均无完整摆动。右转候选将实测中位数提高到约 −0.264 rad/s，最少摆动为 25 次。其 −0.25 rad/s 实测约 −0.201 rad/s，最少摆动为 23 至 24 次，横向绝对误差中位数仍为 0.133–0.135 m/s，超过 0.10 m/s 门槛。左转候选在 +0.40 rad/s 的实测中位数为 +0.255 至 +0.303 rad/s，每条最少摆动 14 至 17 次。

归档 SHA-256 为 `4305be2d0d7b3226ee2dde1cf1c66829eaca48235bc689152f02714462cbb6ab`。将复算脚本解到同一目录，运行 `python audit-terrain-yaw-handoff.py /path/to/terrain-yaw-handoff`。 [轨迹、权重校验清单与复算](https://github.com/Mtrya/go2-stride/releases/tag/terrain-yaw-handoff-cpu)

## 结论

右转候选在 −0.40 rad/s 的三种前序状态均达到预定门槛，左转候选覆盖两种幅值和全部前序状态。较慢的右转受横向漂移限制。结果支持进一步比较连续偏航混合，并要求同时复查前进与偏航组合以及原越障行为。运动阶段由离线步骤接手，结果覆盖开发平地的纯轴指令。
