# 45 mm 台阶的平台起点与落地采样

[Issue #86](https://github.com/Mtrya/go2-stride/issues/86) 检查把起点移到平台内，能否在 Genesis 采到 45 mm 开发台阶的离台和下方支撑。上一轮延长结算线增加了低级台阶的曝光，但 45 mm 回合连旧终点都未到达。Hoeller 等从平台顶部开局训练下降，为这里单独验证落地段的采样提供依据。 [上一轮曝光](stair-exit-training.md) · [Hoeller 等 §IV-B.2](https://arxiv.org/html/2306.14874#S4.SS2.SSS2)

## 设置

源权重为平衡采样的 `training/policy-0150.pt`，SHA-256 为 `905fb30e3d54d19b11977a431b18b70c7faaba803840145823c389e29e477f21`。提交 `1aa87ac75ae5676e2add7653a47dd69032e2b1b8` 在 Ubuntu CPU 上使用 Genesis 1.5.0 和锁定依赖。保持同一策略、控制、站姿和脚部摩擦倍率 1.0，在同一批场景中测六个条件。 [源权重](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-balanced-commands) · [实测 CI](https://github.com/Mtrya/go2-stride/actions/runs/47126713475)

45 mm 四级台阶的平台高 0.18 m，平台范围 x = 1.61–3.61 m。地面起点 x = 0，两个平台起点 x = 2.86 和 3.21 m，平台组将名义站姿平移到上表面。每个起点各配对 0.34 和 0.50 m/s 两档，先给 0.60 s 零指令，再保持前向指令直到正常终止或结算。旧机身结算线为 x = 1.81 m，诊断统一使用 x = 4.06 m 的延长结算线。其他训练环境随场景创建，只有六个台阶环境进入统计。

每 20 ms 在 Genesis 重置前保存机身、四个碰撞球位置及足端竖向净接触力。首个物理步之前只记录几何。足球后缘过 x = 3.61 m、球底不高于 0.03 m 且竖向净接触力大于 1 N 时，计为该脚首次在平台下方支撑。按首次观测分别统计机身越过远端、每只脚完全越过远端和首次下方支撑，并记录之后还采到了多少控制步。该运行用来测采样范围，没有做 PPO 更新。

```bash
source=/path/to/rough-terrain-balanced-commands/training/policy-0150.pt
archive=/path/to/stair-platform-start
scratch=$(mktemp -d)
uv run --locked --extra genesis python "$archive/measure.py" "$source" \
  "$archive/rough-terrain-balanced-commands.toml" "$scratch/replay"
```

## 实测结果

四个平台条件的 16 个初始足球完整位于平台范围内，球底高于表面约 1.63 mm。前 0.60 s 的命令为零，各组机身仍前漂约 0.135–0.140 m。较近的平台起点在 0.44–0.54 s 时两只前足球完全过远端，早于前进指令。这组可提供下方前足接触样本。若要比较前进速度对离台的作用，较远起点给指令留下更多时间。

| 起点 X | 前向指令 | 机身首次过远端 | FL / FR 首次下方支撑 | 首次下方支撑至终止的控制步数，含首步 | 终止 |
| --- | ---: | ---: | ---: | ---: | --- |
| 0 m | 0.34 m/s | — | — | 0 | 5.56 s 出侧界 |
| 0 m | 0.50 m/s | — | — | 0 | 6.22 s 出侧界 |
| 2.86 m | 0.34 m/s | 1.72 s | 1.74 / 1.84 s | 19 | 2.10 s 到延长结算线 |
| 2.86 m | 0.50 m/s | 1.60 s | 1.68 / 1.68 s | 7 | 1.80 s 失稳或数值终止 |
| 3.21 m | 0.34 m/s | 0.98 s | 1.08 / 1.04 s | 10 | 1.22 s 失稳或数值终止 |
| 3.21 m | 0.50 m/s | 0.98 s | 1.08 / 1.06 s | 5 | 1.14 s 失稳或数值终止 |

地面对照的最大机身 X 分别为 0.792 m 和 1.360 m。两条回放连旧结算线也未到达。四个平台条件均采到两只前足在下方支撑，各有 5–19 个控制样本覆盖首个支撑及之后的状态。所有条件都未记录后足下方支撑。2.86 m、0.34 m/s 时，两只后足球已分别于 2.04 和 1.90 s 完全越过远端，但机身在 2.10 s 到达 4.06 m 延长线，回合随即重置。

平台起点把采样推进到了离台和前足落地。最有区分力的下一步是固定 2.86 m 起点与 0.34 m/s，在两组只改变结算线，检查额外时间能否采到后足支撑，还是回合会先失稳。完整落地此次仍未得到验证，后续训练应保留原地面起点。 [六条原始轨迹与复跑脚本](https://github.com/Mtrya/go2-stride/releases/tag/stair-platform-start-cpu) · [主训练 #26](https://github.com/Mtrya/go2-stride/issues/26)
