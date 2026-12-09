# 台阶顶平台长度对开发集 `stairs` 判定的影响

对应 Issue：[#534](https://github.com/Mtrya/go2-stride/issues/534)（观察来源 [#532](https://github.com/Mtrya/go2-stride/issues/532)）

> 2026-12-09 更新：团队已批准把 `stairs` 验收场景的顶平台直接修正为 4.0 m（[#537](https://github.com/Mtrya/go2-stride/issues/537)）。原 `stairs-platform` 补充用例已并入主用例，下文的 2.0/4.0 m 对照保留为修复依据。

## 问题

开发集 `stairs` 用例的 `finish` 段要求以 0.5 m/s 前进 6 s，但台阶顶平台只有 2.0 m。用 [#530](https://github.com/Mtrya/go2-stride/issues/530) 的巩固臂复跑时，基座在 `x=2.21 m` 开始 `finish` 段，走满 6 s 需要约 3 m，而平台在 `x≈3.61 m` 结束；策略在第 517 步（10.34 s）于 `x=3.765 m` 摔下。

本轮要回答：**摔倒是否只是平台截断造成的？平台足够长时，同一策略能否通过 `finish` 和 `stand`？**

## 做法

- 新增 `TerrainParameters.stair_platform_m`（默认 2.0 m，训练场景行为不变），并增加补充用例 `stairs-platform`：除顶平台长度改为 4.0 m 外，地形、命令序列、路线门限与 `stairs` 完全一致，不计入 17 项开发集通过数（与 `ramp-platform` 同一机制）。该临时用例已按 #537 合并进 `stairs` 主用例。
- 权重：#530 巩固臂 `policy-0200.pt`，SHA-256 `dfbbd0b5c025e54dbd2eccfb0dcbc015df3a12171c666690f8edfc01e7ce59db`。
- 本地 MuJoCo，`tools/eval_acceptance.py --split dev --no-video --case stairs --case stairs-platform`，两场使用同一权重和调度。

## 结果

| 指标 | `stairs`（平台 2.0 m） | `stairs-platform`（平台 4.0 m） |
| --- | ---: | ---: |
| 完成步数 | 517 / 695（摔倒） | **695 / 695** |
| 摔倒 | 是，10.34 s | 否 |
| 路线完成 | 是 | 是 |
| 四足清障时间 | 5.90 s | 5.90 s |
| 最大基座 x | 3.765 m | 4.925 m |
| `finish` vx RMSE | 窗口未完成 | **0.0169 m/s** |
| `stand` 水平速度 RMS | 窗口未完成 | **0.0101 m/s** |
| `stand` 四足着地 | 窗口未完成 | **100%** |
| `stand` 抬脚次数 | 窗口未完成 | **0** |
| `approach` vx RMSE | 0.1978 m/s（失败） | 0.1978 m/s（失败） |
| `terrain-stop` 水平速度 RMS | 0.2751 m/s（失败） | 0.2751 m/s（失败） |
| `terrain-stop` 四足着地 | 12%（失败） | 12%（失败） |

两场的 `approach` 与 `terrain-stop` 轨迹逐位相同（同一前缀），说明延长平台只影响末段。本地 `stairs` 的摔倒时间、步数、最大 x 与发布的 [#530 开发集 summary](https://github.com/Mtrya/go2-stride/releases/tag/go2-530-consolidate) 一致（10.34 s、517 步、3.765 m）。

## 结论

1. **平台截断是摔倒的直接原因。** 同一策略在 4.0 m 平台上以相同前缀完成整条路线，`finish` 跟踪 0.0169 m/s、末段站立 0.0101 m/s / 四足着地 100% / 零抬脚，判据全部通过，没有摔倒。要容纳 `finish` 段，平台末端至少需要到约 `x=5.2 m`（平台长度约 3.6 m），4.0 m 留有余量。
2. **平台长度不是 `stairs` 用例的唯一失败原因。** `approach`（爬台阶时无法保持 0.45 m/s）和 `terrain-stop`（不会在台阶上停住：12% 四足着地、9 次抬脚）在两种平台长度下都失败，且与平台无关。这两项属于速度跟踪与台阶停步行为，需要单独的能力改进。
3. **[#530](https://github.com/Mtrya/go2-stride/issues/530) 记录中的一处表述需要更正。** 原文写 `approach`/`terrain-stop`/`left-oblique`/`right-oblique` 四段通过，但发布 summary 与实际复跑都显示 `approach` 和 `terrain-stop` 未通过；前四段只是有完整评分窗口，`finish`/`stand` 因摔倒没有窗口。该记录已在本分支修正。

因此，在 #532 的口径决定中，建议把三件事分开读：

- **路线完成与摔倒位置**：`route_completed=True` 且摔倒发生在平台边缘之后，说明爬台阶能力已具备；
- **末段落地**：延长平台即可让 `finish`/`stand` 通过，不依赖新奖励；
- **用例整体通过**：还要解决 `approach` 的爬台阶速度跟踪与 `terrain-stop` 的台阶停步。

## 产物

- `src/go2_stride/mujoco/terrain.py`：`stair_platform_m` 参数；
- `tools/eval_acceptance.py`：`stairs` 验收场景使用 4.0 m 顶平台（#537），不再保留单独的 `stairs-platform` 用例；
- 本记录；两场的 `summary.json`、`velocity.csv`、`feet.csv`、`body.csv` 见 Release `go2-534-stairs-platform`。
