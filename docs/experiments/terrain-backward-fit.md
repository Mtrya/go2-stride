# 后退示范的全层与末层更新

[#225](https://github.com/Mtrya/go2-stride/issues/225) 检验独立加入后退能力能否保住已有地形和停步。#223 在同一固定 Actor 的物理状态上复核三条后退示范，运动段均达标。Kumar 等关于微调的研究提示可对照固定特征和全层更新。本轮以闭环表现和原能力是否保留为判据。 [筛选记录](terrain-motion-distill.md) · [Kumar 等](https://openreview.net/pdf?id=UYneFzXSJWh)

## 配置与复跑

两组均在锁定的 MuJoCo 4.1.0、Ubuntu CPU 上运行。起点为 #221 的 `weights/blend-50.pt`，后退教师为 #182 的 `training/policy-0300.pt`。三条示范各 300 帧，只收录经过速度和摆足复核的非零指令段。两组以同样的批量、采样种子和学习率拟合示范及起点动作，原动作标签覆盖平地其他运动、零指令和十个开发场景。使用 Adam，学习率 0.00005，种子 1，500 次更新，每项每批 128 帧。两组唯一训练变量是更新整个 Actor 或仅末端线性层。均按第 100、250、500 步保存并验证。 [起点](https://github.com/Mtrya/go2-stride/releases/tag/terrain-stop-checkpoint-blend-cpu) · [教师](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-three-axis-gpu) · [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47436836089)

每份固定权重通过原评估入口运行十条平地、十个开发地形、八条六秒停步，以及三条后退工况。预留地形留作最终验证。用归档内校验清单核对输入，将起点命名为 `source.pt`、教师命名为 `flat-three.pt`，与 `run.py`、`evaluate.py` 放在同一处。

```bash
git switch --detach 79e10efd6359f0380926d75730dffd877360ef1f
fixture=/path/to/fixture
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c weights-sha256.txt)
uv run --locked python "$fixture/run.py" "$fixture" "$scratch/result"
```

## 结果

云端作业完成，88 项测试通过、15 项跳过。由逐帧 CSV 复算七份固定权重的 217 条评估路线，以及三条教师回放。三个后退段依次为站姿起步 −0.50 m/s、站姿起步 −0.30 m/s、前进后再后退 −0.50 m/s。后退运动段要求前后、横向、角速度绝对误差中位数分别不超过 0.15 m/s、0.10 m/s、0.20 rad/s，四足各至少完成两次摆动。表内停步以原十条平地路线的 12 个运动后归零段计数。

| 权重 | 后退运动段 | 完整平地路线 | 开发地形 | 原运动后停步 | 延长诊断达到连续半秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 起点 | 0/3 | 2/10 | 10/10 | 12/12 | 8/8 |
| 全层 100 | 0/3 | 0/10 | 9/10 | 0/12 | 0/8 |
| 全层 250 | 1/3 | 0/10 | 6/10 | 0/12 | 0/8 |
| 全层 500 | 1/3 | 0/10 | 5/10 | 0/12 | 0/8 |
| 末层 100 | 0/3 | 2/10 | 9/10 | 6/12 | 1/8 |
| 末层 250 | 0/3 | 0/10 | 8/10 | 1/12 | 1/8 |
| 末层 500 | 0/3 | 0/10 | 7/10 | 1/12 | 0/8 |

全层第 250 步通过 −0.30 m/s 后退运动段，其纵向误差为 0.093 m/s。第 500 步通过前进后接 −0.50 m/s 后退运动段，纵向误差为 0.082 m/s。同一第 500 步权重直接从站姿后退 −0.50 m/s 时达到速度阈值，左前足只有一次完整摆动。两个通过的运动段之后都未通过停步。全层第 500 步的原动作拟合误差低于第 250 步，开发地形通过数从 6 个降到 5 个。六份新权重均未通过 55 mm 障碍；末层第 100 步通过的完整平地路线是右移和左转，起点通过的是前进和再起步。八条延长诊断在各权重上均未摔倒。

原始归档含六份新权重、动作标签、复跑代码及轨迹。SHA-256 为 `c3ea698c24c09b5f0e5fec33fad4f6f2ffb69d53fe272b36a2cdc385d214d39f`。解包后将复算脚本放到同一个目录，用 `python audit-terrain-backward-fit.py /path/to/terrain-backward-fit` 和 `python audit-terrain-backward-fit-development.py /path/to/terrain-backward-fit` 检查示范、后退、平地、地形和停步。 [权重、轨迹与复算](https://github.com/Mtrya/go2-stride/releases/tag/terrain-backward-fit-cpu)

## 结论

本轮单种子、同批量的拟合中，全层更新使两种后退工况分别在两个权重上达标，但这些权重均未保住原能力。末层更新也损失了停步和越障，其能达到的后退误差与摆足表现随工况变化。保留固定起点做后续开发对照。下一轮需要检验原动作监督的状态覆盖，尤其是新后退动作结束时的站姿恢复与高障碍接触。左移示范资格由独立状态对照复核。 [左移实验](https://github.com/Mtrya/go2-stride/issues/227)
