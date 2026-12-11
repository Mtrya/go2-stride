# 同回合上台阶后逐级下行课程（#589）

对应 Issue：[#589](https://github.com/Mtrya/go2-stride/issues/589)，由 [#581](https://github.com/Mtrya/go2-stride/issues/581) 的负结果引出。判据在读取本轮结果前登记于 [Issue 评论](https://github.com/Mtrya/go2-stride/issues/589#issuecomment-7584106478)。

## 问题与判据

#581 确认现有上台阶训练在平台附近结束，独立下台阶课程是另一环境；而验收的 `terrain-straight-through` 台阶子场景要求上行后继续逐级下行。要回答的是：把“上行 → 平台 → 逐级下行”放进同一训练回合，是否改善直行穿越，同时不破坏其他能力？

预登记的唯一处理差异是 `[terrain] stair_round_trip_fraction = 0.25`；采用一个检查点需让 `terrain-straight-through` 台阶子场景四足清障并完成路线，开发总分不低于同预算末次对照，`stairs` 与 `stairs-down` 不退化，之后才运行一次预留集并要求 ≥14/21。

## 实现

- `TerrainCurriculumConfig.stair_round_trip_fraction` 默认 0。启用时从非平台、非固定最大等级的上坡台阶环境中选出该比例，使用 `stair_round_trip_course()` 生成上行台阶、平台与逐级下行；终点在下行之后，`stair_exit_clearance_m` 仍启用时再向后延长。
- 选中环境与独立下坡课程互斥，默认路线和 MuJoCo 验收场景不变。`training.jsonl` 新增 `terrain.stair_round_trip` 的 `environments/crossings/failures/route_exits`。
- 冻结实现提交 `4d86ea2`，完整处理组配置提交 `5741d26`。20 项真实 Genesis 地形测试通过，新增 2 项覆盖配置校验、路线几何、终点、高度查询与计数；`ruff check .` 和 `git diff --check` 通过。

一次处理组启动在处理组读取配置前失败：后台运行期间工作分支被切换到另一实验分支，配置文件暂时不在工作树。对照组当时已完成且不受影响；处理组从冻结提交在同一 GPU 上重跑，最终完成 400 次更新。该故障不改变配置或权重，但说明运行期间不要切换工作分支。

## 运行配置

- 起点：#570 发布 0600，`policy-0600.pt`，SHA-256 `51649f1326415eb9ea4e6e24b9ef1e2f6018808697f7f3788acb5d5ebec8a275`。
- 两臂：seed 1、1024 环境、rollout 24、400 次更新、每 100 次存点；对照用 `configs/perceptive-v2-stage-c-flight-085.toml`，处理组用 `configs/perceptive-v2-stair-round-trip.toml`，两者除这一个地形字段外逐行一致。
- 硬件：RTX 5060 Ti；Genesis 1.5.0、MuJoCo 4.1.0、`torch==2.14.1+cu130`。训练末次 reward 对照 2.720、处理 2.720，falls 均为 0。
- 评估：固定开发 21 项 + `stairs-down`/`sprint-stop`；预留集只对合格候选运行一次。

## 结果

训练日志确认真实暴露：处理组有 10 个往返环境，累计 crossings `[10, 10, 11, 12, 123]`、failures `[0, 0, 0, 1, 2]`、route exits 全 0；对照组没有该字段。这是训练经历，不是成功率。

| 权重 | 21 项开发 | 原 17 项 | `stairs` | `stairs-down` | 直行四子场景（阶/障/崎/碎） |
| --- | ---: | ---: | :---: | :---: | :---: |
| 对照 0100 | 16/21 | 14/17 | 通过 | 失败 | 通过 / 通过 / 失败 / 失败 |
| 对照 0200 | 17/21 | 15/17 | 失败 | 通过 | 通过 / 失败 / 通过 / 通过 |
| 对照 0300 | 15/21 | 13/17 | 失败 | 通过 | 通过 / 失败 / 通过 / 失败 |
| 对照 0400 | 15/21 | 13/17 | 失败 | 失败 | 通过 / 通过 / 通过 / 失败 |
| 处理 0100 | 13/21 | 12/17 | 失败 | 通过 | 通过 / 失败 / 通过 / 通过 |
| 处理 0200 | 14/21 | 13/17 | 通过 | 失败 | 通过 / 通过 / 通过 / 失败 |
| 处理 0300 | 15/21 | 13/17 | 失败 | 通过 | 通过 / 通过 / 通过 / 失败 |
| **处理 0400** | **15/21** | **13/17** | 失败 | 失败 | **通过 / 通过 / 通过 / 通过** |

处理 0400 SHA-256 为 `2f7f4ac55f9c167f4ba8abcc989173af215cee5f5350c46ee5d2cae6e1c9adae`。其开发总分与对照末次持平（15/21），`stairs`/`stairs-down` 也没有退化，直行四子场景整体首次全过；按登记判据被选为唯一候选。预留集一次结果：15/21，原 17 项 14/17；失败为 `stairs`、`obstacles`、`push-forward`、`extreme`、`high-speed-slalom`、`ramp-sprint-through`，直行的 rubble 子场景仍失败。

代表录像取开发直行台阶子场景的同一场景与日程。抽帧看到两臂末次权重都上平台并继续下行，未见摔倒；静态帧不能显示四足清障时序，正式判定以逐帧接触和 CSV 为准。

## 结论

1. **课程实现按预期生效**：真实训练入口确认往返路线被走过，默认行为与独立下坡未变。
2. **预登记判据被满足，但原始因果假设没有得到支持**：所有对照检查点的台阶子场景本来就已通过，处理组没有在该子场景上带来可归因的改善。末次处理组的四子场景全过，差异出现在 rubble 子场景，而这是登记时未预设的次要观察，应作为后续线索而不是本轮结论。
3. **不采用为新默认课程，不移动 demo 标记**：预留集 15/21 达到门槛，但没有同预算对照的预留对比，单种子也无法区分路线因素与训练噪声。按负/不确定结果归档，并把 rubble 直行失败另作跟踪。
4. **限制**：torch 版本相对锁文件有环境差异；只跑一个种子、一个处理比例；运行期间曾有上述一次处理组启动故障，已重跑。

## 产物

[Release `go2-589-stair-round-trip`](https://github.com/Mtrya/go2-stride/releases/tag/go2-589-stair-round-trip) 含两臂八个检查点、训练日志与配置、逐检查点开发/诊断/预留 summary 和 CSV、直行台阶对照录像及 manifest。归档 `go2-589-stair-round-trip.tar.gz` 为 72,223,620 字节，SHA-256 `14f162e5e67f100b82442bb10e7eea97baace0d6d0caa888aab787402e6d369f`；上传后已从 GitHub 重新下载并核对字节数与摘要。
