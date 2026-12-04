# 地形课程续训后平地四向与停步能力的独立复核（#169）

## 问题与判据

[#26](https://github.com/Mtrya/go2-stride/issues/26) 从 #152 收紧组第 30 次缩放权重 `policy-0030.pt`（四向固定 6/6、停步 14/14）出发，用 `configs/rough-terrain-scaled-curriculum.toml` 接入 9 级复杂地形课程，第 600 次得到 `training-v2/policy-0600.pt`，在 **development 10 场景上通过 9/10**。但 #26 的交付评论把「未复核 #126 的平地四向与停步能力是否因地形续训而退化」列为仍开放事项。

`GOAL.md` 要求**同一份**主策略权重同时做到复杂地形速度跟踪与自然步态／走停。因此本单回答一个可判定问题：

> 9 级地形课程续训后，平地六路线门控（forward / backward / left / right + restart + change-direction，共 14 个停步段）是否仍全数通过？如果退化，退化发生在哪个检查点、哪些方向、是否伴随可观察的步态异常？

**主判据**（与 #152 / [#166](https://github.com/Mtrya/go2-stride/issues/166) 完全相同的评分器）：六路线 pass 数、14 个停步段 pass 数、逐段实测速度中位数与绝对误差中位数、每足完整摆动次数。

**次判据**：每路线代表性 MP4 逐帧判读拖脚、滑移、连续碎步、机身姿态；足端 CSV 的支撑期水平滑速、接地占比、摆动次数，以及 `base_z_m` 极差与 `proj_gravity_z`。

**对照设计**：同一台机器、同一 Python/ffmpeg、同一评估器，同时复跑 Release 内的起点 `reproduction/policy-0030.pt` 与候选 `training-v2/policy-0600.pt`。起点相对 #166 发布判定的最大数值偏差用于排除评估主机差异；候选相对起点的偏差归因于续训。另对全部 16 个检查点只跑四方向，定位能力丢失的时点。

本单**只做开发平地复核**，不触碰 #6 预留 held-out 地形、极端大杆量、实时遥控与跨地形录像（属 [#27](https://github.com/Mtrya/go2-stride/issues/27) 的独立验收范围），也不据本单结果宣告主交付达标。

## 运行配置

| 项 | 值 |
| --- | --- |
| 代码版本 | `main` `44d71bcc4096bd44553693b5a66d797262b8e860`（含 #164、#167） |
| 权重来源 | Release [`terrain-curriculum-scaled-continuation`](https://github.com/Mtrya/go2-stride/releases/tag/terrain-curriculum-scaled-continuation) 的 `results.tar.gz`（32,128,962 bytes） |
| 起点 | `reproduction/policy-0030.pt`，SHA-256 `4e2a4a97db9749599bbdabdbf032ad31b4b99a8f7323c69b969759a31b5c1e41` |
| 候选 | `training-v2/policy-0600.pt`，SHA-256 `e54532e91674cc9c54f4750a72f7711e2d1b1a7028fb14976d856a39e4512cbc`（与 Release `manifest.json` 一致） |
| 候选网络 | Actor obs 45（纯本体）、Critic obs 60（含 12 个高度探针）、`hidden_sizes=(256,128,64)`、`initial_std=0.8`、`normalize_observations=False`、observation scales `command=(2,2,0.25), ang_vel=0.25, dof_pos=1.0, dof_vel=0.05, lin_vel=2.0` |
| 评估入口 | `tools/review_flat_gait.py --checkpoint <权重> --output <目录>`（六路线，每路线 1 段 MP4 + 逐足 CSV），评分器为 `tools/run_scaled_flat_ppo.py::score_segments` |
| 检查点扫描 | `issue169_sweep.py`：16 个权重 × 4 个单轴路线，同一评分器，不导出视频 |
| 环境 | Windows 11、项目 CPU torch 2.15.0、MuJoCo 4.1.0、Gyan FFmpeg 9.1；与 #26 的 CUDA 训练不同机不同 rollout |
| 复跑 | Release 内 `reproduction/run.sh`、`compare.py`、`frames.py`、`sweep.py`、`commands.md` |

`load_policy` 实测候选权重可直接被平地 MuJoCo 入口加载（Actor/control 与 #126 scaled 系列一致），因此无需改配置或适配层即可做同口径对照。
## 结果

### 1. 六路线门控：6/6 → 2/6，但停步 14/14 保留

同机同评估器、同一份六路线配方：

| 权重 | 六路线 pass | 14 个停步段 | 摔倒 | 相对 #166 基准偏差 |
| --- | --- | --- | --- | --- |
| `reproduction/policy-0030.pt`（起点） | **6/6** | **14/14** | 0 | 每一路线 `max_rollout_delta = 0`、`max_segment_median_delta = 0.0` |
| `training-v2/policy-0600.pt`（候选） | **2/6** | **14/14** | 0 | 前向 rollout 偏差 0.247，后退 3.19，换向 2.60 |

起点与本团队 [#166](https://github.com/Mtrya/go2-stride/issues/166) 发布的六路线判定**逐位一致**（所有数值偏差为 0），因此下面的差异不是评估主机或复跑噪声，只能来自权重本身。

候选仅 `forward` 与 `restart` 通过；`backward`、`left`、`right`、`change-direction` 失败。四个失败路线的**停步段全部通过**，失败全部集中在运动段：

| 路线 | 目标指令 | 实测速度中位数 | 绝对误差中位数 (vx, vy, wz) | 每足完整摆动 |
| --- | --- | --- | --- | --- |
| backward | −0.50 m/s | **0.0005 m/s** | (0.500, 0.000, 0.003) | FL 0 / FR 0 / RL 1 / RR 2 |
| left | +0.25 m/s 横移 | 0.077 m/s | (0.069, **0.206**, 0.094) | FL 19 / FR 14 / RL 11 / **RR 0** |
| right | −0.25 m/s 横移 | 0.195 m/s | (0.128, 0.109, 0.065) | FL 25 / FR 24 / RL 25 / **RR 0** |
| change-direction 第二段 | +0.25 m/s 横移 | **0.0004 m/s** | (0.000, 0.250, 0.005) | 四足全 0 |

即使是通过的 `forward`，步态也明显退化：起点四足摆动 55/55/12/49 次，候选降到 23/22/22/23；`base_z_m` 运动段极差从 0.0089 m 增至 0.0452 m（约 5 倍）。

### 2. 检查点扫描：退化不是 600 次才发生

对 Release 内全部 16 个检查点（起点 + v1 4 个 + v2 12 个）各跑四方向单轴门控：

| 检查点 | 四方向 pass | forward / backward / left / right 速度中位数 (m/s) |
| --- | --- | --- |
| `reproduction/policy-0030.pt` | **4/4** | 0.615 / 0.550 / 0.321 / 0.298 |
| `training-v1/policy-0050.pt` | 0/4 | 0.785 / 0.448 / 0.380 / 0.345 |
| `training-v1/policy-0200.pt` | 0/4 | 0.728 / 0.064 / 0.196 / 0.394 |
| `training-v2/policy-0350.pt` | 0/4 | 0.687 / **0.000** / 0.274 / 0.330 |
| `training-v2/policy-0600.pt` | 1/4 | 0.640 / **0.000** / 0.077 / 0.195 |

`training-v1` 与 `training-v2` 的第 50/100/150/200 次权重在四方向上的 `motion_median` **完全相同**（逐位一致），与 #26 记录中「v1 为 200 次、v2 为同起点同种子重跑 600 次」一致，可作为扫描内部的复现校验。

退化分两个阶段，性质不同：

- **早期（第 50 次）**：四方向都还在移动，甚至更快（forward 0.785 m/s 超出 0.50 目标），但门控 0/4。逐段核对显示失败来自**零指令停步段失稳**（停步段速度中位数 0.195–0.233 m/s，阈值 0.08）与**前进超调**（vx 误差 0.283，阈值 0.15）。即续训一开始就改变了速度标定与停步行为。
- **后期（第 350 次起）**：backward 速度中位数降到 0.000 m/s 并持续到 600 次；left / right 逐步衰减；到第 600 次，停步段已恢复到 14/14，但**方向控制只剩前进**，且左/右移的右后足 `RR` 完整摆动为 0。

### 3. 录像与足端轨迹

Release 内 `frames/` 的 four 张对照拼帧图（上排起点、下排候选，运动段 t = 2.0 / 3.5 / 5.0 / 6.5 s）已逐张亲自判读：

- `forward`：两排都持续前进，但候选机身明显压低、前足贴地拖行，步幅变小，与 `base_z_m` 极差放大及摆动次数减半一致。
- `backward`：起点持续后退且四足交替抬起；候选四个时刻几乎原地不动，机身前倾低头，前足持续搭地——与 0.0005 m/s 实测速度一致。
- `left` / `right`：起点有明显横移与四足摆动；候选横移很小，一只后足持续贴地，机身姿态低于起点——与 `RR` 0 次摆动一致。

足端 CSV 定量：`backward` 候选 FL 接地占比 1.000、FR 仅 0.050 而支撑期滑速 0.245 m/s；`left` 候选 RR 接地占比 1.000、0 次摆动，FR 接地占比 0.123 而滑速 0.519 m/s；`right` 候选 RR 接地占比 0.940、0 次摆动。这些不是「走慢了」，而是**步态结构本身改变**。

## 结论

**回答本单问题：9 级地形课程续训让平地四向与停步能力明显退化，`training-v2/policy-0600.pt` 不能作为 `GOAL.md` 所需的同一份主交付统一权重。**

证据支持的具体判断：

1. 六路线门控从 6/6 降到 2/6，14 个停步段仍 14/14；退化集中在方向性运动（后退、横移、换向），不是摔倒或整体失控。
2. 退化在续训第 50 次就已出现（停步失稳 + 前进超调），并非 600 次长训练才发生；第 350 次后后退能力归零，第 600 次横移进一步衰减。**单纯减少训练预算不能恢复四向能力**，加预算也不曾恢复。
3. 起点在本机复跑与 #166 发布判定逐位一致，排除了评估主机差异；同一份权重在 #26 开发地形 9/10、在平地门控 2/6，说明「开发地形通过」与「平地四向走停保留」是两件独立的事，不能互相推断。
4. 唯一保留 `forward` 的路线也伴随机身压低、摆动次数减半、`base_z` 极差放大 5 倍，因此也不能称为「平地自然步态未受影响」。

**对验收路径的影响（有证据的判断）**：#27 的「同一份权重完成四类地形 + 预留地形 + 实时遥控 + 代表性录像」不能沿用 `policy-0600.pt` 直接做最终独立验收；否则平地自然步态与四向跟踪一项就已经不成立。可行的下一步是在续训中显式保留平地四向/停步（如混合平地回放、约束策略更新幅度、或联合评分选检查点），或由 #126 侧产出同时满足两套门控的候选后再交给 #27。本单不替团队决定方案。

**边界与推测（明确区分）**：以上是本开发 split、本六路线门控、本 MuJoCo 环境下的实测结论。地形课程配置采用 `mix_command_axes = true` 与 `command_ranges = [[-0.35, 0.75], [-0.25, 0.25], [-0.65, 0.65]]`，前向指令区间偏正、且课程主要奖励越障前进——**推测**这使策略逐步收缩到前向步态，但本单没有做单因素消融，不能据此归因，需要另开对照实验。本单未检验 held-out 预留地形、极端大杆量、实时遥控与跨地形录像（均属 #27），未复核 #6 预留参数，也未评估 `policy-0600.pt` 在 Genesis 端的平地能力；未宣告主交付达标。

## 复跑产物

全部产物见 Release [`terrain-continuation-flat-retention`](https://github.com/Mtrya/go2-stride/releases/tag/terrain-continuation-flat-retention)：两份权重的六路线 `summary.json`、12 份轨迹/足端 CSV、12 段 MP4、`gait-metrics.json`、四张对照拼帧图、`comparison.json`、16 检查点 `checkpoint-sweep.json`、复跑脚本与 `manifest.json`。核心命令：

```bash
uv run --locked python tools/review_flat_gait.py \
    --checkpoint <policy-0030.pt|policy-0600.pt> --output <new-dir>
python reproduction/compare.py start/summary.json candidate/summary.json \
    <#166 baseline summary.json> comparison.json
python reproduction/sweep.py   # 16 checkpoints x 4 directions
```
