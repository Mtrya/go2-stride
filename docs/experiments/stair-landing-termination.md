# 45 mm 台阶离台时的终止判据

[Issue #96](https://github.com/Mtrya/go2-stride/issues/96) 追踪延长结算后仍未获得后足下方支撑的原因。上轮把终止统一标记为失稳或数值异常，此处重放相同六组条件，在重置前单独记录三个实际判据。 [上一轮配对](stair-landing-finish.md)

## 方法

提交 `dc0568f62ba0b9b255a3c775a1468927565e688b` 用 Ubuntu CPU、Genesis 1.5.0、种子 1 和已发布平衡权重 `training/policy-0150.pt` 重放。开发台阶高度为 45 mm，平台高 0.18 m、远端 x = 3.61 m，结算线为 x = 4.36 m。地面和 x = 2.86、3.21 m 的平台起点各用 0.34 和 0.50 m/s，两档均先给 0.60 s 零指令。 [源权重](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-balanced-commands) · [复跑 CI](https://github.com/Mtrya/go2-stride/actions/runs/47136829655)

每个 20 ms 控制步记录投影重力、机身竖向净接触力、仿真错误标记、足端位置和关节目标及实测角度。按实际环境规则判定机身倾角超过 60°、机身竖向净力超过 1 N 或出现数值异常。记录器逐帧核对三者的逻辑或与环境返回的标记相同。每只脚完全越过平台、球底不高于 0.03 m 且竖向净力大于 1 N 时计为下方支撑。

后足世界高度等于机身高度减去机身坐标下的单位重力与足端相对位置的点积。固定起点帧的足端相对位置来估算机身旋转分量，再用终点帧姿态计算足端相对位置变化的分量。这是运动学分解，不能从中单独推断动作或碰撞的因果作用。

```bash
source=/path/to/rough-terrain-balanced-commands/training/policy-0150.pt
archive=/path/to/stair-landing-termination
scratch=$(mktemp -d)
uv run --locked --extra genesis python "$archive/measure.py" "$source" \
  "$archive/rough-terrain-balanced-commands.toml" "$scratch/replay" 0.75
```

## 复现与结果

主条件仍在 1.74 和 1.84 s 观测到两只前足在下方支撑，后足在终止前均未取得下方支撑。六组都未触发仿真数值错误。四个平台起点达到机身竖向接触判据时，倾角尚未超过 60°。

| 起点 X | 指令 | 终止时刻与条件 | 机身倾角 | 终止步机身竖向净接触力 |
| --- | ---: | --- | ---: | ---: |
| 0 m | 0.34 m/s | 5.74 s 出侧界 | 22.18° | 0 N |
| 0 m | 0.50 m/s | 6.22 s 出侧界 | 41.89° | 0 N |
| 2.86 m | 0.34 m/s | 2.24 s 机身接触 | 54.38° | 411.0 N |
| 2.86 m | 0.50 m/s | 1.80 s 机身接触 | 55.54° | 213.9 N |
| 3.21 m | 0.34 m/s | 1.22 s 机身接触 | 58.72° | 45.7 N |
| 3.21 m | 0.50 m/s | 1.14 s 机身接触 | 43.06° | 53.1 N |

主条件在 2.10 s 的旧结算时刻，机身倾角为 28.29°，后足球心高度为左 225.4 mm、右 94.8 mm。到 2.24 s，两者均升至约 343 mm，后足竖向净力仍为 0。分解这一段的世界高度变化如下。

| 后足 | 球心总升高 | 机身平移 | 机身旋转 | 足端相对机身的变化 |
| --- | ---: | ---: | ---: | ---: |
| 左后 | +117.8 mm | −16.2 mm | +142.5 mm | −8.6 mm |
| 右后 | +249.0 mm | −16.2 mm | +132.9 mm | +132.3 mm |

左后足升高主要由机身姿态变化解释，右后足的相对机身运动与姿态变化两项接近。这个固定权重的离台缺口发生在前足落地后的支撑转换。后续配方可把保持机身姿态与形成后足下方支撑分别量化，并保留碰撞终止条件。Hoeller 等的下台面策略也将前足接地和后足随后下落分别观察；机器人形态、落差和观测不同，本组结果仅用于 Go2 开发台阶训练诊断。 [逐帧轨迹、实际关节目标与复跑脚本](https://github.com/Mtrya/go2-stride/releases/tag/stair-landing-termination-cpu) · [Hoeller 等 §II-A](https://arxiv.org/html/2306.14874#S2.SS1) · [主训练 #26](https://github.com/Mtrya/go2-stride/issues/26)
