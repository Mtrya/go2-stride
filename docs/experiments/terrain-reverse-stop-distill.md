# 后退末段的停步动作监督

[#233](https://github.com/Mtrya/go2-stride/issues/233) 在相同后退末段状态上对照原策略与已通过首秒停步门槛的教师动作。#229 的平地 35% 教师在两份后退拟合策略产生的状态上首秒停步达标，六秒诊断尚未连续达标。#231 复用了非后退运动的归零观测，训练所得权重仍无法在后退后及时停住。 [配对停步回放](terrain-reverse-stop.md) · [闭环状态覆盖](terrain-backward-state-coverage.md)

## 配置与复跑

锁定 MuJoCo 4.1.0，Ubuntu CPU，控制周期 0.02 s。复跑 #229 两条合格教师轨迹，分别为全层第 250 步站姿 −0.30 m/s 与全层第 500 步前进后接 −0.50 m/s。平地 35% 教师在后退结束时接手，记录首秒 100 帧归零观测和实际动作，以及 #221 原 Actor 在同一批观测上的动作。

训练从 #221 起点出发，两组都用 #231 的回标配方，总保留批量为 128 帧，后退监督 128 帧。新增 64 帧停步监督的权重为 0.5，两组使用同一抽样顺序与观测，只切换末段的动作标签。使用 Adam、种子 1、学习率 0.00005，保存第 100、250、500 步。验收覆盖原十个开发地形、十二个运动后停步、至少一条完整后退与停步。延长停步、足端和原平地命令分别复核。未使用预留地形。

将 #221 的 `weights/blend-50.pt`、#225 的 `labels.pt` 和两份全层权重、#205 的 `weights/flat-35.pt` 及 #231 的 `student-state-labels.pt` 按权重校验清单命名。与 `run.py`、`evaluate.py`、`backward_fit.py`、`reverse_stop.py` 放在同一目录。 [#221](https://github.com/Mtrya/go2-stride/releases/tag/terrain-stop-checkpoint-blend-cpu) · [#225](https://github.com/Mtrya/go2-stride/releases/tag/terrain-backward-fit-cpu) · [#205](https://github.com/Mtrya/go2-stride/releases/tag/terrain-flat-actor-interpolation-cpu) · [#231](https://github.com/Mtrya/go2-stride/releases/tag/terrain-backward-state-coverage-cpu) · [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47444051165)

```bash
git switch --detach 475f815dc7d563d8d3c89dd9666fadd8e56fb96d
fixture=/path/to/fixture
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c weights-sha256.txt)
uv run --locked python "$fixture/run.py" "$fixture" "$scratch/result"
```

## 结果

云端作业 88 项通过、15 项跳过。两条教师回放的速度与机身 CSV 与 #229 对应轨迹的前 400、750 帧逐项一致。两种动作监督目标在共同 100 帧上的 RMSE 为 0.076。逐帧复算七份固定权重的 217 条闭环路线。

| 权重 | 后退运动段 | 后退及随后停步 | 完整平地路线 | 开发地形 | 原运动后停步 | 延长诊断连续半秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 起点 | 0/3 | 0/3 | 2/10 | 10/10 | 12/12 | 8/8 |
| 原动作 100 | 0/3 | 0/3 | 0/10 | 8/10 | 2/12 | 1/8 |
| 原动作 250 | 1/3 | 0/3 | 0/10 | 2/10 | 1/12 | 0/8 |
| 原动作 500 | 2/3 | 1/3 | 0/10 | 1/10 | 3/12 | 0/8 |
| 教师动作 100 | 0/3 | 0/3 | 0/10 | 7/10 | 1/12 | 0/8 |
| 教师动作 250 | 1/3 | 0/3 | 0/10 | 2/10 | 0/12 | 0/8 |
| 教师动作 500 | 2/3 | 1/3 | 3/10 | 2/10 | 6/12 | 0/8 |

两组末权重在不同后退工况上联合达标。教师动作组从站姿执行 −0.50 m/s，纵向误差为 0.106 m/s，后续停步平移与偏航中位数为 0.059 m/s、0.049 rad/s。原动作组在前进后执行 −0.50 m/s，纵向误差为 0.143 m/s，后续停步平移与偏航中位数为 0.068 m/s、0.041 rad/s。教师动作组第 500 步通过的三条完整平地路线为后退、右移和左转，起点通过前进和再起步。六份新权重均失去 55 mm 障碍并只在 0–2 个开发地形的末段达到参考停步门槛。

原始归档 SHA-256 为 `62fda8c6cbd3504bf31116267309707ce122e6a707c8bd48fe8de6cf33879153`。把复算脚本解到同一目录，运行 `python audit-terrain-reverse-stop-distill-development.py /path/to/terrain-reverse-stop-distill`、`python audit-terrain-reverse-stop-distill-movement.py /path/to/terrain-reverse-stop-distill /path/to/terrain-reverse-stop` 和 `python audit-terrain-command-phases.py /path/to/terrain-reverse-stop-distill`。第二个目录来自 #229。 [权重、轨迹及复算](https://github.com/Mtrya/go2-stride/releases/tag/terrain-reverse-stop-distill-cpu) · [#229 原始轨迹](https://github.com/Mtrya/go2-stride/releases/tag/terrain-reverse-stop-cpu)

## 结论

本轮单种子对照中，教师监督使第 500 步出现一条通过全部阶段的后退路线。对照组也在另一条路线获得后退与随后停步，六份新权重均未保住原地形与停步能力。开发仍沿用 #221 固定起点。后续单独评估冻结起点并在后退指令下连续叠加现有动作，检查干扰能否限制在指令变化附近。 [冻结策略对照](https://github.com/Mtrya/go2-stride/issues/235)
