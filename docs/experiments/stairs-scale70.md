# 从 #543 policy-1600 做 0.70 动作尺度续训（#562）

对应 Issue：[#562](https://github.com/Mtrya/go2-stride/issues/562)，依据 [#560](https://github.com/Mtrya/go2-stride/issues/560) 的动作饱和诊断。

## 问题与判据

#560 确认动作幅值上限是高速段的直接瓶颈：2.8 命令下 #542 的归一化动作饱和率 36.7%，小腿 46–66%、大腿 33–62%；把 `action_scale_rad` 从 0.50 放宽到 0.70 后，0400 在 2.8 命令实测 2.806 m/s、3.5 命令 3.297 m/s，但开发集从 13/17 掉到 12/17。

#543 `policy-1600` 是当前地形最强候选（独立复核开发集 14/17、预留集 12/17，stairs 停步、stairs-down、sprint-stop 均通过），但仍是 2.35 m/s 小跑。本轮检验：从它用 0.70 动作尺度续训 400 次，能否保留地形通过（≥13/17）并把 2.8 命令做到 2.8 m/s 以上。

## 做法

- 起点 `go2-543-long-budget/policy-1600.pt`，SHA-256 `55b53f23a5baa563ed9b1737c57d298613beb411aa1a262802b3c4aef3a19f76`。
- 配方 `configs/perceptive-v2-stage-c-stairs-speed-scale70.toml`：复制 #543 的 `stairs-speed-long` 配方，仅把 `iterations` 改为 400、`checkpoint_every` 改为 100、`action_scale_rad` 改为 0.70；命令范围与地形课程不变。
- 续训使用 `--allow-action-scale-change`；1024 envs、seed 1、每 100 存点，Colab T4、Genesis 1.5.0。
- 评估：开发集与预留集 17 项（`--no-video`）、`stairs-down`/`sprint-stop`、极速探针 2.8/3.0/3.2/3.5（`--allow-above-limit` 仅诊断）、0400 的动作饱和复核。

## 结果

训练末次 reward 2.60、falls 2、整体 vx RMSE 0.123。

| 检查点 | 2.8 命令 | 3.0 | 3.2 | 3.5 |
| --- | --- | --- | --- | --- |
| 0200 vx / 最长离地 | 2.827 / 0.02 s | 3.024 / 0.04 s | 3.191 / 0.04 s | 3.357 / 0.04 s |
| 0400 vx / 最长离地 | **2.835 / 0.02 s** | 3.024 / 0.04 s | 3.174 / 0.04 s | 3.064 / 0.04 s |

0400 在 2.8 命令下实测 2.835 m/s，无摔倒；动作饱和率 4.3%（0.70 尺度下），max|a| 0.986。最长连续离地仍只有 0.02–0.04 s，没有持续飞行相。

开发集 **13/17**：失败 `stairs`（`terrain-stop`）、`obstacles`（`terrain-stop`）、`rubble`（`terrain-stop` 与 `right-oblique/vy`）、`push-forward`（`recover`/`stand`/`route`）；`height` 已通过（0.70 尺度让 crouch/low-walk 可达）。

预留集 **13/17**：失败 `stairs`、`obstacles`、`rubble`、`push-forward`；`height` 通过。`stairs-down` 与 `sprint-stop` 均通过（补充组 2/2）。

与起点 #543 `policy-1600` 对比：

| 指标 | #543 policy-1600 | #562 0.70 续训 |
| --- | ---: | ---: |
| 开发集 | 14/17 | 13/17 |
| 预留集 | 12/17 | **13/17** |
| 2.8 命令实测 | 2.35 m/s | **2.84 m/s** |
| `height` | 失败 | **通过** |
| `rubble` / `push-forward` | 通过 | 失败 |
| `stairs-down` / `sprint-stop` | 通过 | 通过 |

## 结论

1. 0.70 动作尺度与 #543 的地形配方可以共存：预留集从 12/17 升到 13/17、`height` 通过、速度从 2.35 升到 2.84 m/s，`stairs-down`/`sprint-stop` 未退化。代价是开发集从 14/17 掉到 13/17（丢 `rubble` 与 `push-forward`，两者都含停步/恢复失败）。
2. 仍没有持续飞行相：这是更快的对角小跑。要跑步/奔跑步态，下一步应继续放大动作尺度（0.85–1.0）或在高速段放宽 `upright`，而不是条件飞行奖励。
3. 这是目前唯一在 2.8 命令下实测 ≥2.8 m/s 且预留集 13/17 的候选，可作为 demo 的速度候选；但开发集比当前 demo 标记（#543 policy-1600，14/17）少 1 项，是否替换 `go2-demo.json` 需独立复核/负责人决定。当前标记仍指向 #543 policy-1600。

## 产物

- 数据：`assets/stairs-scale70/`（开发集、预留集、诊断、极速与动作饱和 summary）。
- 权重、训练日志、开发集/预留集/诊断原始输出：Release `go2-562-stairs-scale70`。
- 配置：`configs/perceptive-v2-stage-c-stairs-speed-scale70.toml`。
- PR：[#563](https://github.com/Mtrya/go2-stride/pull/563)。
