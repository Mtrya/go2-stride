# 冻结地形策略的连续后退动作叠加

[#235](https://github.com/Mtrya/go2-stride/issues/235) 检验动作叠加能否把全层训练的地形回归限制在受影响的指令段。#231 的回标第 500 步通过三种后退运动，但原十个开发地形只过三个，三条后退后均未通过短时停步。Johannink 等把基础控制和学习到的修正相加。这里将基础控制固定，用已有 Actor 的动作差作修正，先在仿真检查运动改善与站停回归。 [#231 报告](terrain-backward-state-coverage.md) · [Johannink 等](https://arxiv.org/pdf/1812.03201)

## 配置与复跑

三组均基于 #221 的 `weights/blend-50.pt`。两种动作来源分别是 #182 的 `training/policy-0300.pt` 和 #231 的 `student-state/policy-0500.pt`。在 `tanh` 后的有界动作空间混合，采用 `weight = p²(3−2p)`、`p = clamp(−vx / 0.30, 0, 1)`。前进及零指令沿用原 Actor 的确切动作，−0.30 m/s 及更快的后退使用对应候选动作。混合不修改请求指令，上一动作连续进入下一步观测。使用锁定的 MuJoCo 4.1.0、Ubuntu CPU，控制周期 20 ms，无新增训练。组间使用相同开发地形种子 103。

评估包含十条平地、十个开发地形、八条六秒停步、三条既有后退加三条变速或换向诊断。额外诊断为 −0.15/−0.30/−0.50/−0.15 m/s、直接从 −0.50 切到 +0.50 m/s，以及 −0.20 m/s 后退与 +0.15 m/s 横移、−0.25 rad/s 偏航的组合。门槛沿用前序实验，另报告三条诊断在命令边界处的最大单关节归一化动作差。此对照用两个已发布权重组合评估结构，不作为正式主交付权重。预留地形留给独立验收。 [#221 基线](https://github.com/Mtrya/go2-stride/releases/tag/terrain-stop-checkpoint-blend-cpu) · [#182 教师](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-three-axis-gpu) · [#231 回标权重](https://github.com/Mtrya/go2-stride/releases/tag/terrain-backward-state-coverage-cpu) · [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47445060327)

将三份权重按校验清单重命名，与 `run.py`、`backward_fit.py`、`evaluate.py` 放在同一处。

```bash
git switch --detach 5ae2d3ba3dc5635afcfd386ce3148577974709b1
fixture=/path/to/fixture
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c weights-sha256.txt)
uv run --locked python "$fixture/run.py" "$fixture" "$scratch/result"
```

## 结果

云端作业 88 项通过、15 项跳过。复算三组共 102 条回放。两组叠加的十个开发地形机身与足端 CSV 都和原策略逐字节相同。这批开发地形的纵向请求均为零或前进。两组在普通停步和延长停步的通过数也保留了原策略的成绩。

| 动作来源 | 开发地形 | 完整平地路线 | 原运动后停步 | 延长诊断连续半秒 | 后退运动 | 后退及随后停步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原地形策略 | 10/10 | 2/10 | 12/12 | 8/8 | 0/3 | 0/3 |
| 三轴教师叠加 | 10/10 | 4/10 | 12/12 | 8/8 | 3/3 | 1/3 |
| 回标学生叠加 | 10/10 | 3/10 | 12/12 | 8/8 | 3/3 | 2/3 |

三轴教师叠加新增完整后退和原后向组合路线。回标学生叠加新增完整后退路线，并通过前进后再后退及其停步。两种叠加均未在 −0.30 m/s 后退后于首秒停稳。两组均通过从 −0.50 直接换到 +0.50 m/s 的诊断全程，换向边界处最大归一化动作差分别为 1.478、1.243。原策略同一边界为 1.414。变速的四个运动段中，教师组只有 −0.30 m/s 段达标，学生组均未达标。另设的 −0.20 m/s 三轴组合中，教师组速度达标但仍有足的摆动低于门槛，学生组的速度与摆动均未达标。三个诊断的九条回放均未摔倒。

原始归档 SHA-256 为 `3d4540ddbd3eaaba70d0bb497fea452c1d24e4fbff311cc377c764f9efb8d90f`。将审计脚本解包到同一目录，运行 `python audit-terrain-reverse-action-blend.py /path/to/terrain-reverse-action-blend` 复算速度、摆足、停步、地形和指令边界动作差。 [轨迹及复算](https://github.com/Mtrya/go2-stride/releases/tag/terrain-reverse-action-blend-cpu)

## 结论

在这一开发分割，保持原策略的非负纵向指令输出，同时引入两份既有后退动作，可把开发地形和原停步的损失降至零，并增加符合门槛的后退。这个结果支持进一步验证后退变速和三轴组合，以及将表现较好的组合封装成可由正常入口加载的一份实验权重。现有验收没有覆盖在地形上持续后退、极端连续指令或实操录像。
