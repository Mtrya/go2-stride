# 独立复跑 #26 开发地形结果与 held-out 预留地形泛化（#172）

## 问题与判据

[#26](https://github.com/Mtrya/go2-stride/issues/26) 交付 `training-v2/policy-0600.pt`：开发 10 场景 **9/10**，唯一失败为 55 mm 障碍（无摔倒、未清障）。[#169](https://github.com/Mtrya/go2-stride/issues/169) 独立复核确认同一权重平地六路线仅 **2/6**，不能作为主交付统一权重。

`GOAL.md` 的 MuJoCo 验收证据仍有两条量化空白，本单补齐：

1. 「策略可以迁移并复跑」——由独立环境按发布记录复跑候选权重的开发四类地形结果；
2. 「能应对同类地形的小幅变化」——用训练/调参阶段未用的预留（held-out）参数，在相近难度下用同一策略验证。

**判据**：
- 开发侧：按 #26 `reproduction/commands.md` 原样复跑 `tools/eval_terrain_candidate.py` 的 10 个场景，与 Release 内 `evaluation/best/summary.json` 逐场景对照 `pass / route_completed / fell / first_all_feet_clear_s`，报告最大数值偏差。
- held-out 侧：用同一 checkpoint、同一评估器与 `regular` 协议，在 `split="held-out"`、seed 1619 的 flat / ramp / stairs / obstacles 四场景报告逐轴 RMSE、路线完成、摔倒、存活时间、四足清障时刻与最终机身位置，并导出代表性 MP4 逐帧判读。
- 严格区分观察（轨迹/画面）、数据（指标）与推测（成因）；不预设达标。

## 运行配置

| 项 | 值 |
| --- | --- |
| 代码版本 | 独立 clone，`main` `7abd66360dd346b81c6f783424a6a8a2a7b04104` |
| 权重 | Release [`terrain-curriculum-scaled-continuation`](https://github.com/Mtrya/go2-stride/releases/tag/terrain-curriculum-scaled-continuation) 的 `training-v2/policy-0600.pt`，SHA-256 `e54532e91674cc9c54f4750a72f7711e2d1b1a7028fb14976d856a39e4512cbc`（与 `manifest.json` 一致） |
| 开发复跑 | `tools/eval_terrain_candidate.py`（development、seed 103、10 场景；6 段 MP4） |
| held-out 评估 | 新增 `tools/eval_held_out_terrain.py`，仅调用 `generate_terrain(..., "held-out")` + `eval.main`；不改任何现有工具/配置/训练代码 |
| held-out 参数 | `ramp 10° / stair_rise 50 mm / tread 260 mm / obstacle 60 mm / spacing 480 mm`，seed 1619（`TERRAIN_SETS["held-out"]`，未覆盖任何参数） |
| 环境 | Windows 11、项目 CPU torch 2.15.0、MuJoCo 4.1.0、Gyan FFmpeg 9.1；与 #26 的 CUDA 训练不同环境 |
| 独立性 | 所有场景重新生成，不复用 #26 的场景目录；权重从 Release 下载后校验哈希 |

复跑命令见 Release 内 `reproduction/commands.md`。`tools/eval_held_out_terrain.py` 的 `SCENES` 不使用 `parameter_overrides`，held-out 参数只来自 `TERRAIN_SETS`，避免无意把开发参数带进预留验证。

## 结果

### 1. 开发侧 9/10 独立复现，逐位偏差 0

| 项 | #26 发布 | 本单独立复跑 |
| --- | --- | --- |
| 通过场景 | 9/10 | **9/10** |
| 唯一失败 | `obstacles-55mm` | `obstacles-55mm` |
| 判定一致性 | — | 10/10 场景 `pass / route_completed / fell` 全部一致 |
| 最大数值偏差 | — | **0.0**（所有数值字段逐位相同） |

九个通过场景的前向 RMSE 为 0.129–0.150 m/s，与 #26 记录相同。失败场景 `obstacles-55mm`：跑满 531/531 步、无摔倒、停在 `x=1.153 m`、`first_all_feet_clear_s = None`，与 #26 描述一致。

这证明 #26 的开发地形结果**可由团队可访问版本按发布记录复跑**，不是特定训练环境或场景缓存的产物。

### 2. held-out 预留地形 4/4 路线通过，但需谨慎判读

| 场景 | pass | 摔倒 | 路线完成 | 清障时刻 | vx / vy / wz RMSE (m/s, rad/s) | 存活 | 最终机身位置 (m) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| flat | True | False | True | — | 0.150 / 0.082 / 0.131 | 10.00 s | (5.799, −0.011, 0.274) |
| ramp (10°) | True | False | True | — | 0.128 / 0.061 / 0.110 | 10.04 s | (3.323, 0.473, 0.486) |
| stairs (50 mm) | True | False | True | 6.22 s | 0.140 / 0.057 / 0.126 | 9.56 s | (2.834, 0.187, 0.475) |
| obstacles (60 mm) | True | False | True | 7.36 s | 0.159 / 0.058 / 0.138 | 10.90 s | (3.344, 0.571, 0.274) |

四个场景都完成路线、无摔倒，台阶与障碍都记录到四足清障时刻。逐轴 RMSE 与开发通过场景同量级（vx 0.13–0.16）。路线判定核实：held-out 障碍到达终点 `x=2.34 m` 时 `|base_y| = 0.290 m < 0.35 m` 侧界；终点后继续漂到 `y=0.571 m` 不影响 `route_completed` 的判定口径。

**四张拼帧图已逐张亲自判读**（Release `frames/`）：10° 坡面与 50 mm 台阶上机器人持续爬升、机身俯仰正常、未见打滑或后足卡台阶边缘；障碍场景中四足依次越过。姿态整体仍压得较低，与 #169 在平地观察到的低机身一致，但本单不据此做步态验收判定。

### 3. 「开发 55 mm 失败、held-out 60 mm 通过」不是难度反转，也不证明泛化更强

这是本单最需要防止误读的一点，逐项核清：

- **标称高度不等于实际块高**。`terrain_course()` 对每块障碍按 `obstacle_height_m * rng.uniform(0.65, 1.0)` 取实际高度。held-out 标称 60 mm 的四块实际全高为 **43 / 59 / 42 / 48 mm**；开发 55 mm 场景的四块为 **39 / 48 / 44 / 37 mm**。两者范围重叠，held-out 并非处处更高。
- **布局与种子不同**。seed 103 与 1619 生成不同的块长、块宽、y 偏移和间距（开发 0.45 m、held-out 0.48 m）。对照图可见 held-out 障碍更窄、间距更大。
- **确实是穿越而非侧绕**。held-out 四块在机身 x 通过时，`base_y` 落在各自障碍 y 宽度内的帧数为 38/38、75/75、32/33、27/31；开发 55 mm 在第 2 块（实际 48 mm）滞留 **375 帧**，第 3、4 块从未到达。对照画面显示开发场景机器人反复抬前足搭在块上、位置几乎不变。
- **清障判据的边界**。`first_all_feet_clear_s` 只检查四足 x 方向越过末块远边，不验证足端是否从障碍上方跨过、也不排除贴边挤过；本单用机身 y 轨迹做了补充核对，但没有逐足—障碍几何接触归因。

因此 4/4 只能说明：**在这一组预留参数、这一份种子 1619 布局、这一份权重、这一条 `regular` 指令序列下，四个场景都完成路线且无摔倒**。它不能推出「策略对更复杂地形泛化良好」，也不能与开发 55 mm 的失败直接比较难度。

### 4. 与 #169 并列看，同一权重的证据是分裂的

| 检查 | 结果 |
| --- | --- |
| #26 开发四类地形（本单独立复跑） | 9/10 |
| held-out 预留四类地形（本单） | 4/4 路线通过 |
| 平地六路线门控（#169） | **2/6** |
| 平地 14 个停步段（#169） | 14/14 |
| 55 mm 开发障碍 | 失败（未清障） |

`GOAL.md` 要求同一份权重同时做到复杂地形速度跟踪、自然步态与控制权。地形侧证据为正、平地侧证据为负，两者不能互相抵消或推断。

## 结论

1. **#26 的开发地形 9/10 可独立复跑**：10/10 场景判定一致，所有数值字段偏差为 0，满足「策略可以迁移并复跑」这一条验收证据。
2. **首次取得 held-out 预留地形的量化证据**：10° 坡、50 mm 台阶、60 mm 障碍与平地 four 场景均完成路线、无摔倒，台阶/障碍有四足清障时刻，逐轴 RMSE 与开发通过场景同量级。这是 `GOAL.md`「能应对同类地形的小幅变化」的第一份实测数据。
3. **但不能据此宣告主交付达标**。同一权重平地六路线仅 2/6（#169），55 mm 开发障碍仍失败，且 held-out 4/4 受单一种子、单一布局与清障判据边界限制，不是泛化能力的充分证明。`policy-0600.pt` 仍不能作为主交付统一权重。
4. **对 #27 验收路径的影响**：本单补齐了其阶段 1 的两项量化证据（开发复跑、held-out 泛化）；阶段 2 的极端大杆量遥控对照、MuJoCo 实时遥控演示、代表性步态录像正式验收，以及「另一位成员」交叉复核仍需推进。要完成最终验收，仍需一个同时通过开发地形与平地四向门控的候选权重。

**推测（明确标注，未做消融）**：held-out 障碍通过可能受益于 0.48 m 更大间距与更窄块宽带来的落脚空间，而非更高的抬腿能力；开发 55 mm 失败可能是特定布局下前足反复搭块导致机身无法抬升。这两点需要单因素控制障碍宽度/间距/高度才能归因，本单不做该实验。

**边界**：本单不做极端大杆量遥控对照、实时遥控演示、平地自然步态正式验收、另一位成员交叉复核；不把 held-out 结果用于训练或调参；不改 `AGENTS.md`、`GOAL.md` 或仓库内 skill；不宣告主交付达标。#26 的 9/10 与 #169 的 2/6 结论都不受本单影响，本单只补齐地形侧量化证据。

## 复跑产物

全部产物见 Release [`held-out-terrain-generalization`](https://github.com/Mtrya/go2-stride/releases/tag/held-out-terrain-generalization)：开发 10 场景与 held-out 4 场景的指标 JSON、轨迹/足端 CSV、10 段 MP4、6 张拼帧图、`dev-comparison.json`、复跑脚本与 `manifest.json`。核心命令：

```bash
python tools/eval_terrain_candidate.py policy-0600.pt dev \
    --videos flat ramp-8deg stairs-25mm stairs-45mm obstacles-30mm obstacles-55mm
python tools/eval_held_out_terrain.py policy-0600.pt held-out \
    --videos flat ramp stairs obstacles
python reproduction/compare.py dev/summary.json <#26 best/summary.json> dev-comparison.json
```
