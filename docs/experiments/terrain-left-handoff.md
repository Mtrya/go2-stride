# 左移教师的接管时机

[#227](https://github.com/Mtrya/go2-stride/issues/227) 检查左移教师的摆足失败是否随接管前等待时长变化。#223 中两条回放的速度都在阈值内，各有一只脚只完成一次摆动。Ross 等对闭环状态分布的分析提示在共用的地形策略前缀上改动等待时长，再从相同物理状态比较教师。 [原筛选](terrain-motion-distill.md) · [Ross 等，第 3 节](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf)

## 配置与复跑

起点为 #221 的 `weights/blend-50.pt`。教师使用 #152 的 `stop-025/policy-0030.pt` 与 #182 的 `training/policy-0300.pt`。开发平地上分别测试站立 0.8、1.0、1.2 s，以及从 1 s 站姿出发前进 6 s（0.50 m/s），再等待 0.6、1.0、1.4 s。接管仅持续 6 s 左移（0.25 m/s），末尾 1 s 的零指令由原地形策略执行。每个工况均有一路全程使用原策略的对照。锁定 MuJoCo 4.1.0，Ubuntu CPU，无新增训练或评估种子。

将三个权重按校验清单重命名，和归档中的 `run.py` 一起放在同一目录。 [起点](https://github.com/Mtrya/go2-stride/releases/tag/terrain-stop-checkpoint-blend-cpu) · [四轴教师](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-stop-tracking-cpu) · [三轴教师](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-three-axis-gpu) · [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47438094066)

```bash
git switch --detach fddf0fe0948d5763b85ea37cd3cb16a9dde59c95
fixture=/path/to/fixture
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c weights-sha256.txt)
uv run --locked python "$fixture/run.py" "$fixture" "$scratch/result"
```

## 结果

88 项测试通过、15 项跳过。18 条回放均完成且未摔倒。每种工况的三组轨迹在切换前 40 至 420 帧的机身和足端 CSV 逐项一致，同类工况跨时长的共享前缀也逐项一致。前后速度、横向速度和偏航误差取每段后半的绝对误差中位数。左移三轴上限分别为 0.10 m/s、0.10 m/s、0.20 rad/s，每只脚须有至少两次完整摆动。停步的平移速度和绝对偏航速度中位数上限分别为 0.08 m/s 和 0.10 rad/s。

| 左移前工况 | 原策略摆动最少次数 | 四轴教师右前足次数 | 三轴教师左后足次数 | 达标教师 |
| --- | ---: | ---: | ---: | --- |
| 站立 0.8 s | 0 | 3 | 1 | 四轴 |
| 站立 1.0 s | 0 | 1 | 1 | 无 |
| 站立 1.2 s | 0 | 2 | 1 | 四轴 |
| 前进后等 0.6 s | 0 | 6 | 1 | 四轴 |
| 前进后等 1.0 s | 0 | 1 | 2 | 三轴 |
| 前进后等 1.4 s | 0 | 2 | 2 | 四轴、三轴 |

原策略左移 0/6，横向误差约 0.239 m/s。四轴教师速度 6/6、含摆足的运动段 4/6，三轴教师分别为 6/6 和 2/6。两份教师合计通过六个运动段，覆盖五种等待条件；各组末段停步均通过。#223 的两个原条件分别是三轴教师站立 1.0 s、四轴教师前进后等 1.0 s。本次两者同样分别在左后足、右前足只完成一次摆动，对应运动段误差差异低于 0.000001。

达标片段仍有步态缺陷。四轴教师的右前足在四条达标片段中接触 250 至 254 帧（共 300 帧），左前或左后足接触时的平面滑移速率中位数约 0.19–0.20 m/s。三轴教师两条达标片段的左后足接触 293、294 帧且均仅两次完整摆动。完整摆动计数只是最低门槛。

归档 SHA-256 为 `7dc418697add9a9d15a410bd8ef26f67cca4c10ac380f671ec948b0a2a1d5e49`。解包复算配套文件后，用 `python audit-terrain-left-handoff.py /path/to/terrain-left-handoff` 重算所有指令段、共享前缀和足端统计。 [轨迹、复跑与复算](https://github.com/Mtrya/go2-stride/releases/tag/terrain-left-handoff-cpu)

## 结论

在同一开发初始权重及这里测试的时序上，等待时长改变了最不活跃足的摆动是否过门槛，速度判据仍一致。六个片段可用于训练对照，选入前应保留足端滑移和接触占比指标。新 Actor 仍须通过闭环左移、停步、其他平地指令与地形的共同验证。后退对照显示，同时拟合新动作和原动作的低误差不足以保证旧能力。 [后退闭环对照](terrain-backward-fit.md)
