# 成功后退后的停步教师

[#229](https://github.com/Mtrya/go2-stride/issues/229) 检验原停步教师是否适用于成功后退后的物理状态。#225 的两份拟合权重各通过一个后退运动段，随后均未停稳。三条原后退示范有两条出现同样的缺口。Ross 等指出，后续观测取决于先前动作，因此在各个后退执行方式走到的状态上分别比较停步教师。 [后退闭环对照](terrain-backward-fit.md) · [停步教师原对照](terrain-stop-handoff.md) · [Ross 等，第 3 节](https://proceedings.mlr.press/v15/ross11a.pdf)

## 配置与复跑

Ubuntu CPU，锁定的 MuJoCo 4.1.0，控制周期 0.02 s。三种后退执行方式是 #225 全层第 250 步、全层第 500 步，以及 #221 起点执行前缀、#182 三轴教师执行后退的原示范。三套指令分别是站姿后退 −0.50、−0.30 m/s，以及前进结束后再后退 −0.50 m/s。每组只在最后一次归零时更换策略，对照原运动策略收尾、#26 地形权重、#205 平地 35% 权重。实际状态和上一动作连续，最后零指令延长到 6 s。全部使用开发平地，无新训练。

将 #221 的 `weights/blend-50.pt`、#182 的 `training/policy-0300.pt`、#225 的 `full/policy-0250.pt` 和 `full/policy-0500.pt`、#26 的 `training-v2/policy-0600.pt`、#205 的 `weights/flat-35.pt` 按实验归档清单命名，和 `run.py` 放在同一处。 [#221 起点](https://github.com/Mtrya/go2-stride/releases/tag/terrain-stop-checkpoint-blend-cpu) · [#182 教师](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-three-axis-gpu) · [#225 权重](https://github.com/Mtrya/go2-stride/releases/tag/terrain-backward-fit-cpu) · [#26 地形权重](https://github.com/Mtrya/go2-stride/releases/tag/terrain-curriculum-scaled-continuation) · [#205 平地权重](https://github.com/Mtrya/go2-stride/releases/tag/terrain-flat-actor-interpolation-cpu)

```bash
git switch --detach 06e838cc503470f1f2381d1f517d83c5f5f22d8e
fixture=/path/to/fixture
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c weights-sha256.txt)
uv run --locked python "$fixture/run.py" "$fixture" "$scratch/result"
```

后退运动段要求前后、横向、角速度绝对误差中位数分别不高于 0.15 m/s、0.10 m/s、0.20 rad/s，每只脚有至少两次完整摆动。末段停步检查首秒后半段的平移速度和绝对偏航速度中位数，分别以 0.08 m/s、0.10 rad/s 为上限。连续达标诊断使用每一步的同一双速度门槛，持续至少 25 帧。末两秒净位移用机身世界系平面坐标计算。首次作业因一条权重 SHA-256 录入缺一位，在仿真前退出。复算全部输入校验值后提交修正。 [首次作业](https://github.com/Mtrya/go2-stride/actions/runs/47440050899) · [修正后作业](https://github.com/Mtrya/go2-stride/actions/runs/47440930816)

## 结果

修正后作业 88 项通过、15 项跳过。27 条回放全部完成，无摔倒。九种后退前缀各有三组，前 350 或 700 帧的机身与足端 CSV 在同组内逐项相同。每条回放的机身前缀和 #225 的对应记录也逐项相同。九种前缀中，五种达到后退运动门槛。下表只计这五种。

| 后退方式 | 合格前缀 | 原收尾首秒 | 地形教师首秒 | 平地 35% 教师首秒 | 原收尾连续达标 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原示范 | 3 | 1/3 | 1/3 | 0/3 | 3/3 |
| 全层第 250 步 | 1 | 0/1 | 0/1 | 1/1 | 0/1 |
| 全层第 500 步 | 1 | 0/1 | 0/1 | 1/1 | 0/1 |
| 合计 | 5 | 1/5 | 1/5 | 2/5 | 3/5 |

两个停步教师在五个合格前缀上均未连续达标。平地 35% 教师接手两条拟合权重的后退后，首秒平移速度中位数由 0.178、0.098 m/s 降到 0.046、0.047 m/s，偏航分别为 0.097、0.082 rad/s。该组末两秒净位移约 0.023–0.024 m，低于各自原收尾的 0.384、0.179 m。地形教师的末两秒净位移分别为 0.007、0.003 m，但首秒的平移速度仍过线。原示范的原收尾有三条连续达标，确认时刻为归零后 3.08–3.24 s。

原始归档 SHA-256 为 `c1940dc655aaf168464e3edbec19f8a8090b38ea69ca223e879c2f4e97967d20`。将复算包解到同一目录，用 `python audit-terrain-reverse-stop.py /path/to/terrain-reverse-stop /path/to/terrain-backward-fit` 核对三组逐帧动作后果、运动与停步。第二个目录来自 #225 的原始归档。 [本次轨迹与复算](https://github.com/Mtrya/go2-stride/releases/tag/terrain-reverse-stop-cpu) · [#225 原始归档](https://github.com/Mtrya/go2-stride/releases/tag/terrain-backward-fit-cpu)

## 结论

平地 35% 策略达到预定的短时标签候选门槛，覆盖两条此前无法及时停步的学生状态。它在三条原示范状态上都未通过首秒停步，也未在合格前缀上达到六秒内连续半秒门槛。地形教师末段位移较小，适合用于对照停止后的运动幅度。后续应把首秒过线与持续站稳分别评估，在单一权重上保住其他平地指令和开发地形。 [闭环状态覆盖实验](https://github.com/Mtrya/go2-stride/issues/231)
