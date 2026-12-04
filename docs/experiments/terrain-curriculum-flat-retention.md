# 地形课程续训是否让平地四向与停步能力退化

关联 Issue：[#169](https://github.com/Mtrya/go2-stride/issues/169) · [#26](https://github.com/Mtrya/go2-stride/issues/26) · [#27](https://github.com/Mtrya/go2-stride/issues/27) · [#152](https://github.com/Mtrya/go2-stride/issues/152) · [#166](https://github.com/Mtrya/go2-stride/issues/166)

## 问题与判据

[#26](https://github.com/Mtrya/go2-stride/issues/26) 从 #152 收紧组第 30 次缩放权重（四向固定 6/6 + 停步 14/14）接入 9 级复杂地形课程，第 600 次权重 `training-v2/policy-0600.pt` 在开发 10 场景上达到 9/10，但 #26 交付评论明确把「**未复核 #126 的平地四向与停步能力是否因地形续训而退化**」列为仍开放事项。`GOAL.md` 要求同一份主策略权重同时满足复杂地形速度跟踪与平地走停/自然步态；若续训牺牲了平地能力，该权重不能作为 #27 主交付独立验收的统一候选。

**要回答的问题**：9 级地形课程续训后，平地六路线门控（forward / backward / left / right + restart + change-direction，共 14 个停步段）是否仍全数通过？如果退化，发生在训练的哪个阶段？

**判据与对照的作用**：

| 对照 | 区分什么 |
| --- | --- |
| 起点 `policy-0030.pt` 同机复跑 vs #166 发布的六路线结果 | 排除评估主机/环境差异。若逐位一致，后续差异来自权重本身。 |
| 起点 `policy-0030.pt` vs 续训候选 `policy-0600.pt` | 回答主问题：平地能力是否退化、退化在哪几类指令。 |
| 16 个训练中间检查点的六路线扫描 | 区分「末期波动」与「训练早期即丢失、长期未恢复」，决定是调预算还是改配方。 |

主判据为六路线 pass 数、14 个停步段 pass 数、逐段速度误差中位数与完整摆动次数；次判据为逐足 CSV 的支撑期水平滑速、摆动时长/接地率与摆动高度，以及每路线代表性录像的逐帧判读。

严格只用 development 平地参数，不触碰 #6 预留的 held-out 地形与种子；不做 #27 范围内的 held-out、极端大杆量、实时遥控与跨地形录像。

## 运行配置

- 源码：`main` `44d71bcc4096bd44553693b5a66d797262b8e860`（`tools/review_flat_gait.py`、`tools/run_scaled_flat_ppo.py`、`go2_stride/mujoco/eval.py` 均取自该版本）。
- 权重：GitHub Release [`terrain-curriculum-scaled-continuation`](https://github.com/Mtrya/go2-stride/releases/tag/terrain-curriculum-scaled-continuation) 的 `results.tar.gz`（32,128,962 bytes）内：
  - 起点 `reproduction/policy-0030.pt`，SHA-256 `4e2a4a97db9749599bbdabdbf032ad31b4b99a8f7323c69b969759a31b5c1e41`（与 #152 发布值一致）；
  - 候选 `training-v2/policy-0600.pt`，SHA-256 `e54532e91674cc9c54f4750a72f7711e2d1b1a7028fb14976d856a39e4512cbc`。
- 加载核对：`load_policy` 确认候选 Actor obs 45（纯本体）、`critic_obs_size=60`（terrain 特权高度探针）、`ObservationScales(command=(2,2,0.25), ang_vel=0.25, dof_pos=1.0, dof_vel=0.05, lin_vel=2.0)`、`period_s=0.02`，与 #126 scaled 系列一致，可被平地 MuJoCo 入口直接加载。
- 评估入口（六路线、每路线 1 段 MP4 + 逐足 CSV + `summary.json`）：
  ```bash
  uv run --locked python tools/review_flat_gait.py \
      --checkpoint <checkpoint.pt> --output <dir>
  ```
  配方与 #152 / #166 完全相同：1 s 停步 + 6 s 运动 + 1 s 停步；restart 与 change-direction 各含两段运动；`score_segments` 对运动段要求速度误差中位数不超过 `(0.15|0.10, 0.10, 0.20)` 且四足各有 ≥2 次完整摆动，对停步段要求水平速度中位数 ≤ 0.08 m/s 且偏航误差 ≤ 0.10 rad/s。
- 环境：项目 CPU torch、Windows、Gyan FFmpeg 9.1（`PATH` 需含其 `bin`）。与 #26 的 CUDA 训练不同机、不同 rollout，故设置起点同机对照；未使用 CUDA 覆盖层。
- 中间检查点快扫：复用同一 `ROUTES` 与 `score_segments`，关闭视频导出，对 `training-v1/*` 与 `training-v2/*` 共 16 个检查点逐一评分；另用正式 `review_flat_gait.py`（含视频）对 `training-v1/policy-0200.pt` 与 `training-v2/policy-0500.pt` 交叉验证。
- 复跑脚本、逐足分析、对照与抽帧方法随 [Release 资产](#复跑与产物) 发布；一次性分析脚本的计算口径写在下文。

## 结果

### 1. 起点同机复跑与 #166 基准逐位一致

| 运行 | 六路线通过 | 停步段 | 摔倒 |
| --- | --- | --- | --- |
| #166 发布结果（`policy-0030.pt`，Ubuntu CPU） | 6/6 | 14/14 | 0 |
| 本轮起点同机复跑（`policy-0030.pt`，Windows CPU） | 6/6 | 14/14 | 0 |

`comparison.json` 中六条路线的 `max_rollout_delta` 与 `max_segment_median_delta` 全部为 `0.0`。**评估主机差异被排除**，后续差异只能来自权重变化。

### 2. 地形续训候选明显退化，但停步能力保留

| 运行 | 六路线通过 | 停步段 | 摔倒 | 通过路线 |
| --- | --- | --- | --- | --- |
| 起点 `policy-0030.pt` | 6/6 | 14/14 | 0 | 全部 |
| 候选 `policy-0600.pt` | **2/6** | **14/14** | 0 | forward、restart |

退化集中在运动段的方向跟踪，停步段 14/14 全部保留、无摔倒、无提前终止（400/400、750/750 步）。四个失败路线的实测中位数：

| 路线 | 指令 (vx, vy, wz) | 实测中位数 | 速度误差 | 判定 |
| --- | --- | --- | --- | --- |
| backward | (−0.50, 0, 0) | (0.000, 0.000, 0.003) | 0.500 m/s | 原地静止，未执行后退 |
| left | (0, +0.25, 0) | (0.056, 0.044, −0.046) | vy 0.206 m/s | 横移不足且伴前漂 |
| right | (0, −0.25, 0) | (0.128, −0.141, −0.001) | vx 0.128 / vy 0.109 m/s | 方向错乱，前向漂移 |
| change-direction | 右移段同 right；左移段 (0, +0.25, 0) | (0.000, 0.000, 0.005) | vy 0.250 m/s | 第二段完全静止 |

逐足指标（运动段，起点 → 候选）与录像判读一致：

- **backward**：候选 FL/FR 完整摆动 0 次（起点 37/45 次），接地率 1.00/0.05（起点 0.73/0.47），支撑期滑速中位数约 0.001 m/s，即四足贴地不动。录像下排 2/3.5/5/6.5 s 四个时刻机身位置与姿态几乎不变，与起点上排持续后退形成鲜明对照。
- **left / right**：候选右后足 RR 完整摆动 0 次、接地率 1.00（left）/ 0.94（right），即右后足持续拖地；左移 FR 支撑滑速 0.519 m/s（起点 0.119 m/s）。录像显示候选低蹲、碎步、机身前倾。
- **forward（仍通过）**：候选足端抬升反而更高（FL 摆动高度 P95 0.096 m vs 起点 0.037 m），机身更低、步频更碎——**地形课程学到的高抬腿被带进平地**，改写了原有对角小跑节奏。这不是「平地能力保留」，而是「前进仍能达标但步态已被改写」。

四张起点/候选抽帧拼图见 `docs/experiments/assets/terrain-flat-retention/{forward,backward,left,right}-frames.png`（每图上行起点、下行候选，取运动段 2/3.5/5/6.5 s）。

### 3. 退化发生在训练早期，长期未恢复

对 16 个检查点的六路线快扫（`checkpoint-sweep.json`）：

| 检查点区间 | 六路线通过 | 停步段 |
| --- | --- | --- |
| `training-v1` 第 50 / 100 / 150 / 200 次 | 0/6 | 0/14 |
| `training-v2` 第 50 – 450 次 | 0/6 | 0/14 |
| `training-v2` 第 500 / 550 次 | 0/6 | 5/14 |
| `training-v2` 第 600 次 | 2/6 | 14/14 |

即接入 9 级地形课程后**第 50 次就已丢失全部六路线与停步能力**，直到第 550 次仍为 0/6；第 500 次起停步段开始恢复，第 600 次恢复 14/14 停步与 forward/restart 两条路线，但 backward、left、right、change-direction 仍不通过。用正式 `review_flat_gait.py`（含视频）复跑 `training-v1/policy-0200.pt` 与 `training-v2/policy-0500.pt` 均为 0/6，与快扫判定一致。

结合 #26 同一批权重在开发地形上的结果（200 次 4/10、600 次 9/10），可见**地形通过率的提升与平地四向能力的丢失是同一段训练里同时发生的**：这不是末期波动，也不是简单加预算能解决的退化。

## 结论

**证据排除的假设**：「#26 的 `training-v2/policy-0600.pt` 可以直接作为 #27 主交付独立验收的统一权重」。同机对照排除了评估环境差异；候选在平地六路线上仅 2/6，backward 完全静止、left/right 方向错乱、右后足持续拖地，且退化从训练第 50 次即发生、到第 550 次仍未恢复。因此 #26 的 9/10 只能说明**开发地形上的越障能力**，不能推断为 `GOAL.md` 要求的「同一份权重兼顾复杂地形速度跟踪与平地四向走停」。

**证据支持的判断**：9 级地形课程续训发生了明显的**灾难性遗忘/能力替换**——为通过 45 mm 台阶与 8° 坡，策略改写了步态（把高抬腿带进平地前进），并丢失了后退、横移与换向指令的跟踪；停步能力在后期被重新学会，但方向跟踪没有恢复。

**适用条件与边界**：

- 结论只针对 `configs/rough-terrain-scaled-curriculum.toml` 这一续训配方、种子 1、该 600 次预算与这一条权重链；不排除换配方（如保留四向指令分布、加回放/蒸馏防遗忘、或按 #60 建议调整指令与奖励占比）能同时保住两类能力。
- 本轮**没有**检验 held-out 预留地形、极端大杆量遥控、实时遥控演示、跨地形代表性录像，也不检验三轴组合指令；这些仍属 #27 的独立验收范围。
- 不因本轮结果宣告主交付达标或否决 #26 的地形贡献；#26 的开发地形 9/10 仍是有效进展，问题在于「统一权重」这一前提尚未成立。
- 平地自然步态仍未达标：候选 forward 虽通过门控，但录像显示高抬腿、低蹲碎步，与 `GOAL.md` 的对角小跑参考相反（与 #166 对起点权重的步态结论方向一致）。

**建议后续（另开执行 Issue，不在本单内）**：

1. 按 #165 的配对思路，把「保留四向/停步指令分布」作为地形续训的单因素对照，验证是否是三轴混合指令分布（`mix_command_axes = true`，纵向 `[-0.35, 0.75]`）导致的遗忘。
2. 若需统一权重，考虑从 #152 权重做地形续训时加入四向走停回放或 KL/蒸馏约束，并在每个检查点同时报告开发地形通过率与平地六路线通过率，避免只在末期发现退化。
3. #27 在拿到「开发地形 + 平地四向走停均达标」的单一候选前不宜启动全套独立验收。

## 复跑与产物

Release [`terrain-curriculum-flat-retention`](https://github.com/Mtrya/go2-stride/releases/tag/terrain-curriculum-flat-retention) 的 `results.tar.gz` 含：起点与候选的六路线 `summary.json` / 12 份 CSV / 12 段 MP4、逐足 `gait-metrics.json`、`comparison.json`、`checkpoint-sweep.json`、两轮交叉验证输出、四张抽帧拼图、权重 SHA-256 清单、复跑脚本 `run.sh` 与 `manifest.json`。

复跑（从仓库根目录，ffmpeg 在 `PATH`）：

```bash
uv run --locked python tools/review_flat_gait.py --checkpoint <policy-0030.pt> --output start
uv run --locked python tools/review_flat_gait.py --checkpoint <policy-0600.pt> --output candidate
python issue169_compare.py start/summary.json candidate/summary.json <#166 基线 summary.json> comparison.json
python gait_analysis.py start start/gait-metrics.json
python gait_analysis.py candidate candidate/gait-metrics.json
python issue169_sweep.py <training-v1+training-v2 目录> checkpoint-sweep.json
```

一次性脚本的口径：`issue169_compare.py` 对六路线逐位比较 pass、分段中位数与 `rollout` 数值字段；`gait_analysis.py`（沿用 #156）按 1 s/6 s/1 s 分段统计四足接地率、完整摆动（相邻接触间隔 ≥3 帧）、摆动高度 P95 与支撑期足端水平滑速中位数；`issue169_sweep.py` 复用同一 `ROUTES` 与 `score_segments`、仅关闭视频导出；`issue169_frames.py` 用 ffmpeg 在运动段 2/3.5/5/6.5 s 抽帧并拼成上下两行对照图。
