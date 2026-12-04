# 后退与左移示范的匹配状态接管

[#219](https://github.com/Mtrya/go2-stride/issues/219) 检查两份平地权重能否从同一地形策略状态接手后退或左移，并在归零时交还控制。#215 保留组第 250 步能停步，但后退接近零，左移明显不足。以前一步动作会改变后续观测为依据，先检验闭环接管，再决定是否收集标签。 [#215 停步训练](terrain-stop-distill.md) · [Ross 等](https://proceedings.mlr.press/v15/ross11a.html)

## 方法与复跑

Ubuntu CPU，MuJoCo 4.1.0，20 ms 控制周期。使用 #215 保留组第 250 步作为原策略，#152 第 30 次权重与 #182 第 300 次权重为两份教师。三组共用同一控制配置、仿真状态和上一动作。教师仅接管目标动作的 300 步，其余由原策略执行。每方向覆盖正常幅值、较低幅值，以及前进和停步之后进入目标动作。统计分段速度、四足完整摆动和后续停步。较低幅值沿用原平地段的绝对误差门槛，仅作开发对照。 [#152](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-stop-tracking-cpu) · [#182](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-three-axis-gpu) · [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47431230103)

从归档获取 `run.py` 与 `weights-sha256.txt`。从 #215、#152、#182 分别取 `preserve/policy-0250.pt`、`stop-025/policy-0030.pt`、`training/policy-0300.pt`，重命名为 `terrain-student.pt`、`flat-four.pt`、`flat-three.pt`，与 `run.py` 放在一起。从仓库根目录运行。

```bash
git switch --detach a551f2b717ab7ee49d9f3e2deb96d910ccc7eb66
fixture=/path/to/fixture
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c weights-sha256.txt)
uv run --locked python "$fixture/run.py" "$fixture" "$scratch/result"
python /path/to/audit-terrain-movement-handoff.py "$scratch/result" /path/to/215/flat/preserve-policy-0250
```

审计脚本与 `audit-lateral-mirror.py` 放在一起。归档 SHA-256 为 `115d117ebf180b80a87db108aff510ba15302c11d0ae7b8c598dada178e40631`。 [原始回放与脚本](https://github.com/Mtrya/go2-stride/releases/tag/terrain-movement-handoff-cpu)

## 结果

作业 88 项通过、15 项跳过。18 条回放全部跑完，无摔倒。三组接手前的速度 CSV 分别有 50 或 400 帧逐项一致。原策略的正常幅值两条轨迹与 #215 的归档相比，最大线速度差为 0.000035 m/s、最大偏航速度差为 0.000127 rad/s，分段判断一致。

表中的实测值为目标轴的运动段后半程中位数，单位 m/s。结果列依次为目标动作和后续停步是否通过。

| 目标动作 | 原策略实测／结果 | #152 实测／结果 | #182 实测／结果 |
| --- | --- | --- | --- |
| 后退 −0.50 | +0.000，否／是 | −0.549，是／否 | −0.481，是／否 |
| 后退 −0.30 | +0.000，否／是 | −0.605，否／否 | −0.402，是／否 |
| 前进后后退 −0.50 | +0.000，否／是 | −0.550，是／否 | −0.479，是／是 |
| 左移 +0.25 | +0.015，否／是 | +0.319，否／是 | +0.279，是／是 |
| 左移 +0.18 | +0.023，否／是 | +0.302，否／是 | +0.235，否／是 |
| 前进后左移 +0.25 | +0.012，否／是 | +0.320，是／是 | +0.286，否／是 |

#152 的正常幅值左移从站姿起步时右前足只有一次完整摆动，前进停步后则有三次。#182 的正常幅值左移从站姿起步时左后足有两次摆动，前进后和较低幅值都只有一次。

## 结论

可以优先用 #182 的后退和左移动作，以及 #152 在前进停步后的左移动作，作为下一轮监督的受控参考。数据需要保留起步历史和实际失败片段。尤其是两份教师从站姿后退后交回原策略时都未达停步门槛。此次只在开发平地诊断，复杂地形和用单一权重完成动作仍待验证。
