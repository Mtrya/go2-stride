# 地形候选的零指令平移跟踪对照

[#207](https://github.com/Mtrya/go2-stride/issues/207) 检查收紧全零指令时的平移跟踪尺度，能否改善运动后停步，并保住源权重通过的开发地形。#205 的地形 50% 权重通过全部十个开发场景，但运动后有 11/12 个停步段的平移残速超限。Miki 等为静止平移单设奖励表达式，#152 曾在平地发现收紧平移误差尺度有助于停步。本轮在地形候选中做配对验证。 [起点对照](terrain-flat-actor-interpolation.md) · [平地试验](scaled-flat-stop-tracking.md) · [Miki 等，S7](https://arxiv.org/html/2201.08117#S7)

## 方法与复跑

两组使用同一 `terrain-50.pt`，SHA-256 为 `a8e06deb1b3f9ee4325cfe5e2cede7eaf0f79ba3d6d962eafa6c8f1c8510aeb5`。Ubuntu CPU 使用锁定的 Genesis 1.5.0 和 MuJoCo 4.1.0。种子 1、48 个环境、24 步展开、60 次更新，每 20 次保存权重。课程、奖励和指令分布沿用 #201 的平衡组。基础学习率与上限皆为 5 × 10⁻⁵，Actor 倍率 0.25。两组唯一差异为全零指令平移跟踪指数项的平方误差分母，取 0.25 或 0.025 (m/s)²。非零指令的平移分母均取 0.25。 [起点权重](https://github.com/Mtrya/go2-stride/releases/tag/terrain-flat-actor-interpolation-cpu) · [平衡配方](terrain-candidate-flat-commands.md) · [后台作业](https://github.com/Mtrya/go2-stride/actions/runs/47419413300)

每份权重使用原十条平地路线和种子 103 的十个开发地形。用于停步统计的每段取后 25 帧，计算平移速度范数中位数和绝对偏航速率中位数，并比较 0.08 m/s 与 0.10 rad/s 的原阈值。十次起步前静止使用相同初态。地形复算路线是否在界内到达终点及四足清障。 [平地路线](scaled-flat-ppo.md) · [地形设置](rough-terrain-curriculum.md)

将起点权重与本轮归档的 `run.py`、`balanced.toml` 和 `source-sha256.txt` 放在同一目录。三个复核脚本也放在同一目录。

```bash
git switch --detach terrain-stop-linear-scale-cpu
fixture=/path/to/terrain-stop-linear-scale-input
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c source-sha256.txt)
uv run --locked --extra genesis python "$fixture/run.py" "$fixture" "$scratch/result"
python /path/to/audit-terrain-stop-linear-scale.py "$scratch/result"
```

## 结果

两组各完成 69,120 条转移，其中全零指令均为 2,540 条。两组各记录一次训练摔倒或数值终止。下表由 140 条原始 MuJoCo 回放复算。速度列为各运动后停步段后半程速度范数中位数的再中位数。

| 权重 | 起步前静止 | 运动后停步 | 运动后残速（m/s） | 运动段 | 开发地形 | 55 mm 四足清障 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 起点 | 10/10 | 1/12 | 0.092 | 0/12 | 10/10 | 7.62 s |
| 对照 20 | 0/10 | 1/12 | 0.153 | 0/12 | 8/10 | — |
| 对照 40 | 0/10 | 1/12 | 0.141 | 0/12 | 10/10 | 5.70 s |
| 对照 60 | 0/10 | 3/12 | 0.127 | 0/12 | 8/10 | 6.06 s |
| 收紧 20 | 0/10 | 1/12 | 0.174 | 0/12 | 9/10 | — |
| 收紧 40 | 0/10 | 3/12 | 0.162 | 0/12 | 10/10 | 6.96 s |
| 收紧 60 | 0/10 | 0/12 | 0.170 | 0/12 | 10/10 | 7.62 s |

六份续训权重的平地完整路线均为 0/10。收紧组三个检查点的运动后残速中位数都高于同期对照。第 40 次有更多停步段过线，但该组末权重在 12 个运动后停步段均出现平移超限，偏航均达标。对照组末权重四足越过了 55 mm 障碍，机身未满足路线完成判据。

## 结论

收紧静止平移奖励尺度在这个起点和单种子预算下未恢复走停。收紧组末权重保住开发地形，同时失去了起点的起步前静止。原地形 50% 权重仍更适合做停步诊断。 [权重与逐帧证据](https://github.com/Mtrya/go2-stride/releases/tag/terrain-stop-linear-scale-cpu) · [停步诊断 #209](https://github.com/Mtrya/go2-stride/issues/209)
