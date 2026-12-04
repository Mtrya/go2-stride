# 地形候选归零后的停步策略接管

[#213](https://github.com/Mtrya/go2-stride/issues/213) 在同一物理运动状态上对照两份已有停步权重。#205 中原地形权重和 35% 平地插值权重各通过 22/22 个原始静止段，地形 50% 权重通过 10/10 个开发地形，但只完成 1/12 个运动后停步。Ross 等指出先前动作会改变后续状态分布，因此本轮让两份教师从地形 50% 产生的同一个状态接手。 [#205 筛选记录](terrain-flat-actor-interpolation.md) · [Ross 等](https://proceedings.mlr.press/v15/ross11a.html)

## 配置与复跑

Ubuntu CPU，锁定的 MuJoCo 4.1.0，控制周期 20 ms。三组均用地形 50% Actor 执行第一次起步前静止和所有非零指令。每次收到运动后的全零指令，分别使用原 Actor、原地形权重或平地 35% 权重。MuJoCo 状态和上一动作跨切换持续。三组共用同一部署控制参数，权重都为无记忆本体 Actor。 [源权重](https://github.com/Mtrya/go2-stride/releases/tag/terrain-flat-actor-interpolation-cpu) · [原地形权重](https://github.com/Mtrya/go2-stride/releases/tag/terrain-curriculum-scaled-continuation) · [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47425199665)

使用八条原单运动开发路线并把最后的零指令延长到 6 s，原判据取归零后的首秒后半段。另用原有的前进再起步和横移换向路线，核对交回后是否还能运动。逐项核对每条路线第一次归零前 350 帧的速度和机身位置与对照完全一致，并核对八条无切换路线与 #209 的原始轨迹。报告原 1 s 判据与六秒诊断相关的速度、净位移及接触统计。未使用预留地形。

从本次归档获取 `run.py` 和校验清单。从 #205 取出 `weights/terrain-50.pt`、`weights/flat-35.pt`，从 #26 取出 `training-v2/policy-0600.pt` 并命名为 `terrain-source.pt`。把三份权重与 `run.py` 放在同一目录。从项目根目录执行。

```bash
git switch --detach 7329a0fe40ea1744b830ed6d4910bf4cbb5e84ab
fixture=/path/to/fixture
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c weights-sha256.txt)
uv run --locked python "$fixture/run.py" "$fixture" "$scratch/result"
```

把审计脚本包解压至同一目录。用 `python audit-terrain-stop-handoff.py "$scratch/result" /path/to/terrain-stop-settling` 复算，需要 #209 的原轨迹目录。归档 SHA-256 为 `ebd5e960128f7d286f9b4a3cd968d38b72d6e96c693ce2eae7ad890473125557`。 [本次回放与审计](https://github.com/Mtrya/go2-stride/releases/tag/terrain-stop-handoff-cpu) · [#209 原始轨迹](https://github.com/Mtrya/go2-stride/releases/tag/terrain-stop-settling-cpu)

## 结果

作业 88 项通过、15 项跳过。30 条回放全部跑完，无摔倒。三组首次归零前的 350 帧速度 CSV 完全一致，无切换组八条六秒回放的完整速度 CSV 与 #209 一致。

| 停步时使用的 Actor | 起步前静止 | 原 1 s 运动后停步 | 6 s 内连续 0.5 s 达标 | 4–6 s 平移速率范围 (m/s) | 4–6 s 净位移范围 (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 地形 50% | 10/10 | 1/12 | 1/8 | 0.001–0.070 | 0.002–0.024 |
| 原地形 | 10/10 | 11/12 | 1/8 | 0.001–0.060 | <0.001–0.008 |
| 平地 35% | 10/10 | 12/12 | 0/8 | 0.048–0.049 | 0.023–0.024 |

原地形教师仅左移后的原停步段失败，在后段净位移通常更小。平地 35% 教师八条单运动路线首秒后半段的平移速率中位数为 0.044–0.053 m/s，末两秒绝对偏航速率中位数为 0.056–0.057 rad/s。三组延长回放在 4–6 s 都没有四足同时接触帧。这些统计表明原评分通过以后仍可有小幅振荡。

交回地形 50% Actor 以后，前进再起步的第二段前向速度约 0.680 m/s，目标为 0.50 m/s。横移换向后的左移实测为 0.060–0.062 m/s，目标为 0.25 m/s，三组的右后足均只有一次完整摆动。三组均为 0/12 个运动段通过，完整平地路线也均为 0/10。

## 结论

平地 35% 教师在地形 50% 产生的这批状态上能恢复原 1 s 停步评分，可用作单一 Actor 训练的零指令标签。后续训练仍需用单一权重验证起步、运动、持续停稳和开发地形保持。原地形教师的后期净位移较小，适合保留为六秒诊断参照。本轮的两份接管策略只用于离线回放，现有接管轨迹也没有证明已修复前向超速或横移。
