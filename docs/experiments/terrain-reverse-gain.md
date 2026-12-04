# 后退动作混合饱和速度对照

[#239](https://github.com/Mtrya/go2-stride/issues/239) 在固定基础和后退 Actor 下，检查提高较低后退速度的混合系数能否改善跟踪及摆足。#235 在变速序列的两段 −0.15 m/s 中实测约 −0.026、−0.019 m/s，右后足均无一次完整摆动。−0.20 m/s 三轴组合的机身几乎不动。Johannink 等用基础控制输出叠加修正，本轮只调整已验证叠加的幅度。 [#235 轨迹](https://github.com/Mtrya/go2-stride/releases/tag/terrain-reverse-action-blend-cpu) · [Johannink 等，式 5](https://arxiv.org/pdf/1812.03201)

## 配置与复跑

Ubuntu CPU、MuJoCo 4.1.0、控制周期 20 ms。固定 #221 `weights/blend-50.pt` 与 #231 `student-state/policy-0500.pt`，混合权重为 `p²(3−2p)`，`p = clamp(−vx / saturation, 0, 1)`。对照、两种试验组饱和速度分别为 0.30、0.20、0.15 m/s。指令仍以原有三轴设置传给两个策略，零和前进时保留基础动作。无训练，使用开发平地。

每组复跑原十条平地及 #235 六条后退与换向诊断，另加站姿起步的 −0.15、−0.20 m/s 各六秒。用原速度、足端和停步门槛评分，同时报告低速实测值、净停步和指令边界单关节最大动作差。 [#221](https://github.com/Mtrya/go2-stride/releases/tag/terrain-stop-checkpoint-blend-cpu) · [#231](https://github.com/Mtrya/go2-stride/releases/tag/terrain-backward-state-coverage-cpu)

```bash
git switch --detach 83c139b6c7d63dec3864819f1ec21719cd23dde3
fixture=/path/to/fixture
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c weights-sha256.txt)
uv run --locked python "$fixture/run.py" "$fixture" "$scratch/result"
```

## 结果

88 项测试通过、15 项跳过。复算 54 条回放，无摔倒。0.30 m/s 组的 16 条既有机身及足端轨迹与 #235 完全一致。三组均通过相同的 3/10 条原平地路线及 12/12 个原运动后停步段。

| 混合饱和速度 | 站姿 −0.15 m/s | 站姿 −0.20 m/s | 四个变速段 | 三轴组合 | 三个原后退及随后停步 |
| --- | --- | --- | ---: | --- | ---: |
| 0.30 m/s | 未通过 | 未通过 | 0/4 | 未通过 | 2/3 |
| 0.20 m/s | 通过 | 通过 | 2/4 | 未通过 | 2/3 |
| 0.15 m/s | 未通过 | 通过 | 3/4 | 未通过 | 2/3 |

0.20 m/s 组站姿 −0.15 m/s 的纵向速度中位数为 −0.151 m/s，最少摆动六次，随后停步达标。站姿 −0.20 m/s 实测 −0.306 m/s，仍在原 0.15 m/s 的纵向误差门槛内。0.15 m/s 组站姿 −0.15 m/s 的横向绝对误差中位数约 0.122 m/s，超过 0.10 m/s。变速序列 −0.50 m/s 段的三组最少摆动均不超过一次。0.20 和 0.15 m/s 组在三轴组合上都已使用全部学生动作，三轴仍几乎没有响应，最少摆动为零。

原始归档 SHA-256 为 `83be030f87490b63bff06c8ee793f986548a50e0706d2e21b2edf1bccde44f97`。将复算脚本放在同一目录，运行 `python audit-terrain-reverse-gain.py /path/to/terrain-reverse-gain /path/to/terrain-reverse-action-blend`，第二个目录来自 #235。 [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47447993031) · [轨迹与复算](https://github.com/Mtrya/go2-stride/releases/tag/terrain-reverse-gain-cpu)

## 结论

0.20 m/s 饱和点可作为后续低速单轴测试候选。更早达到全量学生动作不能消除低速三轴组合几乎静止的现象。变速仍出现单足摆动不足。本轮只在开发平地比较这两个权重，正式单文件候选沿用原参数。
