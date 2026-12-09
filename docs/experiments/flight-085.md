# 0.85 动作尺度 + 高速放宽 upright 的飞行相探针（#564）

对应 Issue：[#564](https://github.com/Mtrya/go2-stride/issues/564)，延续 [#560](https://github.com/Mtrya/go2-stride/issues/560)/[#562](https://github.com/Mtrya/go2-stride/issues/562) 的动作幅值路线。

## 问题与判据

#562 已把 2.8 命令做到 2.84 m/s（动作饱和率 4.3%），但最长连续离地仍只有 0.02–0.04 s。本轮检验：把 `action_scale_rad` 从 0.70 提到 0.85，并在 `sprint` 段把 `upright` 惩罚缩到 0.2，能否在 2.8–3.2 m/s 出现 ≥0.10 s 的持续飞行相，同时保持开发集 ≥12/17、预留集 ≥12/17。

## 做法

- 起点 #562 `policy-0400`，SHA-256 `3b5c0df42406533255b8137e84f978bbd862b168d0c78c6cbc6ccc7043d57417`。
- 配方 `configs/perceptive-v2-stage-c-flight-085.toml`：从 #562 的 `stairs-speed-scale70` 复制，改 `action_scale_rad=0.85`、新增 `sprint_upright_scale=0.2`、`iterations=400`；命令范围与地形课程不变。
- 续训 `--allow-action-scale-change`；1024 envs、seed 1、每 100 存点，Colab T4、Genesis 1.5.0。
- 评估：开发集/预留集 17 项（`--no-video`）、`stairs-down`/`sprint-stop`、极速探针 2.8/3.0/3.2/3.5、0400 动作饱和复核。

## 结果

训练末次 reward 2.61、falls 1、整体 vx RMSE 0.115。

| 检查点 | 2.8 命令 | 3.0 | 3.2 | 3.5 |
| --- | --- | --- | --- | --- |
| 0200 vx / 最长离地 | 2.781 / 0.02 s | 2.981 / 0.04 s | 3.204 / 0.04 s | 3.524 / 0.04 s |
| 0400 vx / 最长离地 | **2.819 / 0.02 s** | 3.043 / 0.04 s | 3.265 / 0.04 s | **3.572 / 0.04 s** |

0400 在 2.8 命令下实测 2.819 m/s、3.5 命令下 3.572 m/s，均未摔倒。`airborne_fraction` 升到 17–36%，但**最长连续离地仍是 0.02–0.04 s**：离地由换腿瞬间组成，不是持续飞行相。动作饱和率在 2.8 命令下为 **0%**（max 0.947、p95 0.916）。

开发集 **14/17**：失败 `obstacles`（approach 与 terrain-stop）、`rubble`（terrain-stop/finish/route）、`push-forward`（recover/stand/route）；`height`、`stairs`（含 terrain-stop 与 oblique）均通过。

预留集 **13/17**：失败 `stairs`（terrain-stop 与 left-oblique）、`obstacles`、`rubble`、`push-forward`；`height` 通过。

诊断项：`sprint-stop` 通过，`stairs-down` 失败（`descent/vx_rmse`）——这是相对 #562 的退化。

与 #562 对比：

| 指标 | #562 0.70 | #564 0.85 + upright 0.2 |
| --- | ---: | ---: |
| 开发集 | 13/17 | **14/17** |
| 预留集 | 13/17 | 13/17 |
| 2.8 命令实测 | 2.835 m/s | 2.819 m/s |
| 3.5 命令实测 | 3.064 m/s | **3.572 m/s** |
| `height` | 通过 | 通过 |
| `stairs` | 失败（terrain-stop） | **通过** |
| `stairs-down` | 通过 | 失败 |

## 结论

1. **动作尺度 + upright 放宽继续改善综合能力**：开发集从 13/17 回到 14/17，`stairs` 整项通过，3.5 命令到 3.57 m/s；2.8 命令下动作饱和率降到 0%。
2. **仍没有持续飞行相**：`airborne_fraction` 虽然在 3.5 命令达到 35%，但最长连续离地仍只有 0.04 s。动作幅值已不是 2.8 命令的瓶颈；要跑步/奔跑步态，剩余杠杆更可能是训练命令范围/高速样本占比（现在仍只到 2.8）或步态结构，而不是继续放大动作尺度。
3. **代价**：`stairs-down` 从通过变为 `descent/vx_rmse` 失败；`rubble`/`push-forward` 仍失败。当前 `go2-demo` 标记仍指向 #543 policy-1600，是否替换 #564 需要独立复核并权衡 `stairs-down` 退化。

## 产物

- 数据：`assets/flight-085/`（开发集、预留集、诊断、极速与动作饱和 summary）。
- 权重、训练日志、开发集/预留集/诊断原始输出：Release `go2-564-flight085`。
- 配置：`configs/perceptive-v2-stage-c-flight-085.toml`；`sprint_upright_scale` 默认 1.0，现有配方行为不变。
- PR：[#565](https://github.com/Mtrya/go2-stride/pull/565)。
