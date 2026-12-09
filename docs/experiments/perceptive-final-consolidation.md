# 前视核心最终巩固（#570）

对应 Issue：[#570](https://github.com/Mtrya/go2-stride/issues/570)，从 [#564](https://github.com/Mtrya/go2-stride/issues/564) 续训收口 `stairs-down`、`rubble` 与 `push-forward`。

## 问题与判据

#564 已完成开发集 14/17、预留集 13/17、3.57 m/s 极速与 `stairs`/`height` 通过，但 `stairs-down`、`rubble`、`push-forward` 仍有退化。本轮用原配方继续训练 800 次，逐检查点扫描开发集，目标是开发集 ≥15/17、预留集 ≥13/17，并让 `stairs-down` 与 `sprint-stop` 通过；不抬高命令范围、不新增奖励旋钮。

## 做法

- 起点 #564 `policy-0400`，SHA-256 `f94be1327a736f433888d0dc167edc0c21c0fc4e12cdcfc2117640e80f41044b`。
- 使用 `configs/perceptive-v2-stage-c-flight-085.toml`，命令范围 `[-1.0, 2.8]`、`action_scale_rad = 0.85`、`sprint_upright_scale = 0.2`。运行 2 发布的 `config.json` 和仓库配方均记录 `dof_acc = 0.05`。
- 800 次、1024 envs、seed 1、Colab T4，每 100 次存点；逐检查点评开发集，最优检查点补跑预留集与 `stairs-down`/`sprint-stop`。
- 同一配方跑了两次：运行 1 的 Colab 会话在评测后被回收、权重未上传而丢失，只剩 summary；运行 2 为完整重跑，权重已发布。

## 结果

### 运行 1（2026-12-09，权重丢失，仅 summary 可查）

训练末次 reward 2.69、falls 1、vx/vy/yaw RMSE 0.113/0.066/0.161。

| 检查点 | 开发集 | 失败项 |
| --- | ---: | --- |
| 0500 | 14/17 | obstacles、rubble、push-forward（+extreme 补充项） |
| 0600 | 14/17 | obstacles、rubble、push-forward（+extreme） |
| **0700** | **16/17** | **仅 obstacles**（+extreme） |
| 0800 | 15/17 | rubble（+extreme） |

0700 的预留集为 **15/17**（`obstacles`、`rubble`），`stairs-down` 与 `sprint-stop` 均通过。这一结果曾达到收口目标，但 0700 权重在下载前随会话回收丢失，且运行 2 没有复现；以下把它记为“未复现观察”，不作为候选。对应 summary 保存在 `assets/perceptive-final/unreproduced-2026-12-09/`。

### 运行 2（2026-12-10，完整重跑，权重已发布）

训练末次 reward 2.675、falls 1、vx/vy/yaw RMSE 0.132/0.067/0.167，用时 2138 s。

| 检查点 | 开发集 | 失败项 |
| --- | ---: | --- |
| 0100 | 13/17 | stairs、obstacles、rubble、push-forward（+extreme） |
| 0200 | 13/17 | stairs、obstacles、rubble、push-forward |
| 0300 | 14/17 | obstacles、rubble、push-forward（+extreme） |
| 0400 | 14/17 | obstacles、rubble、push-forward（+extreme） |
| 0500 | 13/17 | stairs、obstacles、rubble、push-forward（+extreme） |
| **0600** | **15/17** | **stairs、obstacles**（+extreme） |
| 0700 | 14/17 | stairs、obstacles、push-forward（+extreme） |
| 0800 | 13/17 | stairs、obstacles、rubble、push-forward（+extreme） |

重跑最优 0600：预留集 **13/17**（`stairs`、`obstacles`、`push-forward`、`low-friction`），`stairs-down` **失败**、`sprint-stop` 通过。0600 的 `stairs` 失败只在 `terrain-stop` 段（平台停步的速度/四足着地/抬脚/关节速度/滑移），`approach`、`route` 与两个斜向段均通过。

### 两次运行的对比

| 候选 | 开发集 | 预留集 | `stairs` | `stairs-down` |
| --- | ---: | ---: | --- | --- |
| 运行 1 的 0700 | 16/17 | 15/17 | 通过 | 通过 |
| 运行 2 的 0600 | 15/17 | 13/17 | 失败（terrain-stop） | 失败 |
| #564（起点） | 14/17 | 13/17 | 通过 | 失败 |

### 发布权重的本机复核

MuJoCo 4.1.0 CPU 复跑前核对了权重 SHA、场景和指令。原用例保留 17 项口径，新增四项按 #572 单列。 [同权重汇总与逐帧轨迹](https://github.com/Mtrya/go2-stride/releases/download/go2-570-final/go2-570-cpu-stress-replays.tar.gz)

| 发布检查点 | 原开发 / 预留 | 扩展开发 / 预留 | 下台阶 / 跑后停步 |
| --- | --- | --- | --- |
| 0600（`51649f13…`） | 15/17 · 12/17 | 17/21 · 14/21 | 失败 · 通过 |
| 0700（`6a3230bb…`） | 14/17 · 11/17 | 16/21 · 12/21 | 通过 · 通过 |

两份发布权重的开发集逐项判定与同 SHA 的 Colab 记录一致。0600 的预留集只有碎石从通过变为失败。首轮 16/17 的 0700 汇总记录为另一个 SHA（`3f4ae706…`），这组总分差同时包含权重差异。

开发障碍中，两份发布权重均四足清障，但途中停步的四足同时着地率分别只有 6% 和 0%，支撑足滑移 P95 为 0.361 和 0.509 m/s。0600 在相同物理状态只遮蔽一个控制步时，触前左前足比真实前视低 20.0 mm（台阶）和 22.9 mm（障碍）；整程遮蔽两条均失去清障能力。 [前视干预脚本与轨迹](https://github.com/Mtrya/go2-stride/releases/download/go2-570-final/go2-570-preview-intervention.tar.gz)

## 结论

1. **收口目标只在首轮记录中达到。** 第二轮在同配方同种子下产出了不同权重，开发集最优 0600 为 15/17 且坡上停步失分。以发布权重的复跑判定候选。
2. **保留 #543 演示标记。** 发布的 0600 与 0700 分别保留高速转向和开发冲坡的部分优势，正式台阶和途中障碍停稳仍待改善。
3. **先验证障碍停步暴露。** 两份发布权重都能跨过开发障碍。#575 补上已有停走序列的障碍采样开关，配对续训判断途中停稳能否改善并保留清障。 [配对判据](https://github.com/Mtrya/go2-stride/issues/570#issuecomment-7561322346)
4. **`rubble` 与 `push-forward` 的收口在运行 1 出现过（0700），在运行 2 未稳定出现**；这两个项与地形课程/停步窗口的耦合值得在下一次复跑中重点记录。

## 产物

- 数据：`assets/perceptive-final/rerun/`（运行 2 的全部 summary）、`assets/perceptive-final/unreproduced-2026-12-09/`（运行 1 的 summary）。
- 权重与训练日志：Release `go2-570-final`（运行 2，含 `policy-0100`–`0800`）。
- 配置：`configs/perceptive-v2-stage-c-flight-085.toml`（未改动）。
