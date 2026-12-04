# 用学生闭环观测回标原动作的后退训练

[#231](https://github.com/Mtrya/go2-stride/issues/231) 检验能否在获得后退能力的同时保留越障和停步。#225 全层更新能改善两种后退工况，但六份新权重全部丢失 55 mm 障碍，三份全层权重的原运动后停步均为 0/12。Ross 等按学习者实际访问的状态查询专家动作。此处采用一次固定的回标，覆盖 #225 两份学生访问的障碍及零指令状态。 [#225 记录](terrain-backward-fit.md) · [Ross 等，第 3 节](https://proceedings.mlr.press/v15/ross11a.pdf)

## 配置与复跑

CPU，锁定的 MuJoCo 4.1.0，控制周期 0.02 s。两组从 #221 的 `weights/blend-50.pt` 初始化，复用 #225 的 `labels.pt` 中 900 帧后退和 7,900 帧原动作。两组第 1 至 500 步使用种子 1、Adam、学习率 0.00005、同样的后退样本与总批量，第 100、250、500 步保存。静态组原动作批量全部由原标签采样；回标组用其中相同的前 64 帧，再从学生闭环的障碍和零指令观测各采 32 帧，动作由冻结的 #221 Actor 查询得到。采集权重是 #225 的 `full/policy-0250.pt` 与 `full/policy-0500.pt`，回放开发种子 103 的 30/55 mm 障碍及七条非后退单运动开发路线。

固定权重通过十条原平地、十个开发地形、八条延长停步与三条额外后退回放。一份权重需通过全部十个开发地形、原十二个运动后停止，并新增至少一个后退及其停步同时达标的工况。分割、尺度与门槛沿用 #225，未用预留地形。试验组同时改变原动作样本来源和抽样构成，可比较整套训练改法，无法单独归因给采样构成或观测来源。

从 #221 与 #225 归档取权重和标签，并按输入校验清单与 `run.py`、`backward_fit.py`、`evaluate.py` 放在一起。 [#221 起点](https://github.com/Mtrya/go2-stride/releases/tag/terrain-stop-checkpoint-blend-cpu) · [#225 权重和标签](https://github.com/Mtrya/go2-stride/releases/tag/terrain-backward-fit-cpu) · [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47441481597)

```bash
git switch --detach d000152f6231b591722ab35beba30cccd4555d01
fixture=/path/to/fixture
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c weights-sha256.txt)
uv run --locked python "$fixture/run.py" "$fixture" "$scratch/result"
```

## 结果

云端作业 88 项通过、15 项跳过。新增 2,124 帧学生障碍状态和 1,400 帧学生零指令状态，18 条采集回放均未摔倒。由原始 CSV 复算七份权重的 217 条评估路线。静态组复现 #225 全层组的动作拟合误差、后退和停步门槛判定，以及地形和平地通过数。

| 权重 | 后退运动段 | 完整平地路线 | 开发地形 | 原运动后停步 | 六秒回放连续半秒达标 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 起点 | 0/3 | 2/10 | 10/10 | 12/12 | 8/8 |
| 静态 100 | 0/3 | 0/10 | 9/10 | 0/12 | 0/8 |
| 静态 250 | 1/3 | 0/10 | 6/10 | 0/12 | 0/8 |
| 静态 500 | 1/3 | 0/10 | 5/10 | 0/12 | 0/8 |
| 回标 100 | 0/3 | 0/10 | 10/10 | 0/12 | 0/8 |
| 回标 250 | 1/3 | 0/10 | 6/10 | 0/12 | 0/8 |
| 回标 500 | 3/3 | 0/10 | 3/10 | 1/12 | 0/8 |

回标第 100 步恢复了 55 mm 障碍路线，6.96 s 四足清障。它在十个地形末段均超出参考停步门槛。回标第 500 步三条后退的纵向误差依次为 0.082、0.149、0.079 m/s，其中低速路线只比 0.150 m/s 门槛低约 0.001 m/s。三条均达到最低摆足次数，随后都未在首秒停稳。该权重通过 2°、4° 坡和 12 mm 台阶三个开发场景。其学生站停观测的动作误差从同期静态组的 0.163 降至 0.134，但原运动后停步仍只有 1/12。

原始归档 SHA-256 为 `d2509421a1a049a4ffeb2a4d2907c4bd5f53ec3435811f1e2c5765b3bd032c42`。解开复算包，在同一目录运行 `python audit-terrain-backward-state-coverage-development.py /path/to/terrain-backward-state-coverage` 和 `python audit-terrain-backward-state-coverage-movement.py /path/to/terrain-backward-state-coverage /path/to/terrain-backward-fit`。第二个目录来自 #225 的原始归档。 [权重、轨迹及复算](https://github.com/Mtrya/go2-stride/releases/tag/terrain-backward-state-coverage-cpu)

## 结论

本轮固定回标在短训练时保留了高障碍路线，在较长训练时扩大了可执行的后退工况。每个检查点仍丢失起点的站停能力，三类后退均达标的检查点同时丢失大部分开发地形。起点继续用作开发对照。后退末段仍需要专门的停步监督，并与现有非后退能力一起验证。 [后退停步教师对照](terrain-reverse-stop.md)
