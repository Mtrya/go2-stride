# 前视核心本地 5060 Ti 复跑（#570）

对应 Issue：[#570](https://github.com/Mtrya/go2-stride/issues/570)。起点与设置来自 [#564](https://github.com/Mtrya/go2-stride/issues/564)，结果交 [#492](https://github.com/Mtrya/go2-stride/issues/492) 独立验收。判据在读取本轮任何结果前登记于 [Issue 评论](https://github.com/Mtrya/go2-stride/issues/570#issuecomment-7582485128)。

## 问题与判据

Mtrya 在 #570 报告过一次开发集 16/17、预留集 15/17 的 0700 结果，但权重随会话回收丢失；同配方重跑没有复现。发布的最优 0600 为开发集 15/17、`stairs` 停步失分、`stairs-down` 失败。要回答的是：同一配方能否在另一位成员的本地 GPU 上产出**可发布、可复跑**且不退化的单一检查点？

采纳条件：同一检查点开发集 ≥15/21，`stairs`、`stairs-down`、`sprint-stop` 均通过，且预留集 ≥13/17；预留集只对这个合格候选运行一次，不逐点筛选，不拼接不同检查点的最好项。开发集 21 项为当前入口的 17 项原用例 + 4 项高速/穿越压力用例，`extreme` 与补充项单列不计入该总数。

## 运行配置

- 代码：主线 `7a332b0`；配置 `configs/perceptive-v2-stage-c-flight-085.toml`，`dof_acc = 0.05`、`action_scale_rad = 0.85`、命令范围 `[-1.0, 2.8]`，未改地形、奖励或 PPO 旋钮。
- 起点：#564 `policy-0400.pt`，SHA-256 `f94be1327a736f433888d0dc167edc0c21c0fc4e12cdcfc2117640e80f41044b`。`tools/check_init_policy.py` 退出 0；2 环境 × 1 更新的真实入口链路检查退出 0。
- 训练：seed 1、1024 环境、rollout 24、800 次更新、每 100 次存点，耗时 1099.6 s。末次日志 mean reward 2.703、falls 0、vx/vy/yaw RMSE 0.074/0.060/0.158 m/s。
- 硬件/环境：RTX 5060 Ti（8 GB）、Genesis 1.5.0、MuJoCo 4.1.0、Python 3.13.14。`uv.lock` 在本机解析出 CPU 版 torch，因此 GPU 训练在同一虚拟环境中补装 `torch==2.14.1+cu130`（归档 `config.json` 记录该版本）；这是本轮相对锁文件的唯一环境差异。
- 评测：`tools/eval_acceptance.py --split dev --no-video`，逐检查点另跑 `--case stairs-down --case sprint-stop`。为与已发布权重比较，用同一验收器补跑 #564 起点和 #570 0600/0700 的开发集；没有为筛选重跑其他权重的预留集。

## 结果

八个检查点的开发集结果（原 17 项按排除四项压力用例与补充/operator 项计算）：

| 权重 | 21 项开发 | 原 17 项 | `stairs` | 原 17 项失败项 |
| --- | ---: | ---: | :---: | --- |
| #564 起点 | 15/21 | 14/17 | 通过 | obstacles、rubble、push-forward |
| #570 发布 0600 | 15/21 | 13/17 | 失败 | stairs、obstacles、rubble、push-forward |
| #570 发布 0700 | 16/21 | 14/17 | 失败 | stairs、obstacles、push-forward |
| 本轮 0100 | 13/21 | 10/17 | 失败 | ramp、stairs、obstacles、rubble、push-forward、low-friction、high-friction |
| 本轮 0200 | 12/21 | 11/17 | 失败 | ramp、stairs、obstacles、rubble、push-forward、low-friction |
| 本轮 0300 | 17/21 | 14/17 | 失败 | stairs、obstacles、rubble |
| **本轮 0400** | **19/21** | **15/17** | **通过** | obstacles、rubble |
| 本轮 0500 | 12/21 | 12/17 | 失败 | stairs、obstacles、rough、rubble、push-forward |
| 本轮 0600 | 12/21 | 11/17 | 失败 | ramp、stairs、obstacles、rubble、push-forward、low-friction |
| 本轮 0700 | 14/21 | 13/17 | 失败 | stairs、obstacles、rubble、push-forward |
| 本轮 0800 | 14/21 | 14/17 | 通过 | obstacles、rubble、low-friction |

诊断项中 `sprint-stop` 八个检查点全部通过；`stairs-down` 通过的是 0400、0700、0800。只有 **0400** 同时满足开发集、两个下台阶/跑停诊断和预登记门槛。其 SHA-256 为 `c53474fdd13bc56afd36e20f6b30fe5ecad297211f38c44cbb17c449890634e2`。

对 0400 运行一次预留集：**17/21**，原 17 项 **14/17**。失败为 `stairs`（平台停步）、`obstacles`（平台停步）、`push-forward` 和 `terrain-straight-through` 的 rubble 子场景；站立、速度方向、高度、ramp、rough、rubble、六向组合和 `extreme` 均保留。开发集 19/21 的失败为障碍与碎块：`obstacles` 是平台停步的四足着地/抬脚/滑移，`rubble` 是速度跟踪、停步与路线完成。

代表录像取自 `go2-mujoco-eval` 的平地、120 mm 台阶、连续起伏、坡面和 0.4→2.8 m/s 跑停日程。逐帧抽样看到机器人完成上台阶、越起伏和上坡，未见摔倒或明显拖地；静态帧不足以判定是否存在持续飞行相，本轮也不声称已解决奔跑步态问题。

## 结论

1. **跨硬件复跑得到可发布的单一候选。** 同配方在 5060 Ti 上的 0400 达到开发 19/21、原 17 项 15/17、预留 17/21、`stairs`/`stairs-down`/`sprint-stop` 全过，满足开跑前登记的判据；按同一验收器，已发布 0600/0700 的开发集分别为 15/21、16/21。先前“同配方不可稳定复现”的结论因此应更新为：权重差异仍存在，但本轮本地硬件产出了可复跑的合格候选。
2. **候选不是全项达标。** 开发与预留的障碍平台停步、碎块路线和预留台阶停步仍失败；相接下台阶训练缺口另见 [#589](https://github.com/Mtrya/go2-stride/issues/589)。本轮不改变验收阈值、held-out 场景或演示标记，是否更新 demo 由 #492 的独立验收与团队决策决定。
3. **限制。** 单一种子、单台本地 GPU；torch 版本与锁文件不同；没有逐检查点扫预留集，也没有多种子估计稳定性。这个结果回答“能否复跑出合格权重”，不回答“所有地形与扰动都已达标”。

## 补充：同权重前视消融（探索 2）

为 [#492](https://github.com/Mtrya/go2-stride/issues/492) 的因果分析补一组证据。判据先登记于 [#492 评论](https://github.com/Mtrya/go2-stride/issues/492#issuecomment-7584122306)：固定候选 0400 与开发场景，只把前视高度替换为基座下方平地，检查首次接触前足端是否失去调整、通过性是否下降。

| 场景 | 真实前视 | 遮蔽前视 | 接触前前足差异（配对 CSV） |
| --- | --- | --- | --- |
| 120 mm 台阶 | 完整 467/467 步、未摔倒、最终 x=2.24 m | 294/467 步摔倒、最终 x=0.61 m | 首触前 FL/FR 最大增高 56.8/88.6 mm，最大前后差 193.7/209.9 mm |
| 离散障碍 | 完整 590/590 步、未摔倒、最终 x=2.63 m | 完整但未清完路线，最终 x=1.58 m | 首触前 FL/FR 最大增高 102.5/77.7 mm，最大前后差 164.0/70.5 mm |

台阶首次接触分别是 2.674 s（真实）与 3.218 s（遮蔽），障碍为 2.988 s 与 2.970 s；配对表只统计两者首次接触前的共同控制步。真实前视在接触前出现可测抬脚/落脚差异，并在台阶上避免遮蔽组的摔倒；障碍中两组都未摔倒，但遮蔽组的行进距离和速度跟踪更差。这不等于证明所有地形都受益，也不替代 #492 的最终因果结论。

## 产物

[Release `go2-570-local-rerun`](https://github.com/Mtrya/go2-stride/releases/tag/go2-570-local-rerun) 含八个检查点、起点权重、训练配置与日志、逐检查点开发/诊断/预留 summary 与 CSV、五次代表录像、manifest 及前视消融资产。主归档 `go2-570-local-rerun.tar.gz` 为 56,693,064 字节，SHA-256 `faa062c05f61e9bce811e49e3d10a8879cb251911b2aac790bfd75575c6c3353`；上传后已从 GitHub 重新下载并核对字节数与摘要。消融资产 `go2-570-precontact-ablation.tar.gz` 为 500,926 字节，SHA-256 `75dce299cef72db38c8a1c883f9b2ac11ed6e9de779e87fa79ab6f1fc22921d2`。
