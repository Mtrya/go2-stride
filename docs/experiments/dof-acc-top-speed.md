# 降低 dof_acc 对极速、腾空与地形通过的影响（#542）

对应 Issue：[#542](https://github.com/Mtrya/go2-stride/issues/542)（依据 [#536](https://github.com/Mtrya/go2-stride/issues/536) 审计）

## 问题

#536 的量级分析显示，2.0 m/s 段 `dof_acc` 惩罚均值 -1.39/步，占惩罚预算约 95%，而 `mechanical_power` 仅 -0.008/步。本实验检验：把 `dof_acc` 从 0.05 降到 0.01，能否在 400 次续训内提高极速或腾空占比，同时保持开发集地形通过。

## 做法

- 配方 `configs/perceptive-v2-stage-c-dofacc-low.toml`：相对 #530 关门控巩固配方只改 `dof_acc = 0.01`、`iterations = 400`；奖励、观测、控制、地形、课程全部不变。
- 起点 #530 `policy-0200.pt`，1024 环境、seed 1、Colab T4；开发集 `--split dev --no-video`。
- 极速探针 `tools/probe_top_speed.py`：固定平地、独立 reset，在 0.5/1.0/1.5/2.0/2.5/2.8 m/s 各跑 3 s，取末 1.5 s 的实测 vx、腾空占比、对角支撑与四足着地。基线在 #530 0200 与阶段 C 0900 上同规程测量。

## 结果

### 极速与腾空

| 命令 | #530 基线 vx / 腾空 | 阶段 C 0900 vx / 腾空 | #542 本臂 vx / 腾空 |
| ---: | ---: | ---: | ---: |
| 0.5 | 0.502 / 0% | 0.470 / 0% | 0.505 / 0% |
| 1.0 | 1.033 / 0% | 1.045 / 0% | 1.007 / 0% |
| 1.5 | 1.556 / 0% | 1.571 / 0% | 1.512 / 0% |
| 2.0 | 1.973 / 0% | 1.977 / 2.6% | 1.935 / 0% |
| 2.5 | 2.226 / 5.3% | 2.215 / 10.5% | 2.250 / 3.9% |
| 2.8 | 2.305 / 7.9% | 2.293 / 13.2% | **2.355 / 6.6%** |

预注册判据是“2.5/2.8 实测 vx 提高 ≥0.2 m/s 或 2.0 m/s 以上腾空提高 ≥3 个百分点”。本臂 2.8 m/s 只提高 0.05 m/s，腾空反而下降 1.3 个百分点，**速度/腾空假设未获支持**。三种策略的极速都停在 2.3 m/s 附近，说明 400 次续训内 `dof_acc` 不是限制极速的主因（或需要更长预算/其他机制）。

### 开发集

**13/17，新最好**（#530 与阶段 C 都是 12/17）。失败 `height`、`low-friction`、`obstacles`、`stairs`，`extreme` 不计入。相对 #530：

- 新增通过 `rubble`；
- `obstacles` 的 `route_completed` 从 False 变为 **True**（仍在 approach/terrain-stop/oblique 失败）；
- `stairs` 仍未通过，但没有摔倒、路线完成，失败只剩 `terrain-stop` 与 `right-oblique/vy_rmse`；
- `low-friction` 的失败收窄为 `terrain-stop/support_slip_p95` 与 `left-oblique/vx_rmse`；
- 训练末次 reward 2.538、falls 1、停滞终止 9；台阶最高档 1833 crossing / 111 failure（0.061）。

降低加速度惩罚没有带来更快步态，却改善了地形行为（rubble 通过、障碍路线完成、低摩擦只剩滑移项）。这与“`dof_acc` 主要塑造平滑/接触行为而非极速”的解释一致；单种子下 +1 项也可能含噪声，但两条地形改善有明确原因码，值得作为 13/17 候选交给独立验收。

## 结论

1. **速度假设负结果**：`dof_acc` 0.05→0.01 在 400 次内没有把极速推过 2.35 m/s，腾空未升；下一臂应按预注册把 `mechanical_power` 从 0.01 提到 0.05 再测，或改用自适应速度课程。
2. **地形假设正结果（单种子）**：开发集 13/17，新最好；`rubble` 通过、`obstacles` 路线完成、`low-friction` 收窄到滑移项。该权重是当前最好的 v2 候选，建议交给 #492 独立验收，并可作为 #543 长预算续训的起点（其当前起点 #539 是 11/17）。
3. 极速探针可复用于后续检查点；2.8 m/s 仍无开发集用例，主交付的高速验证继续用该探针补足。

## 产物

- `tools/probe_top_speed.py` 与三种策略的 `summary.json`（`assets/top-speed/`）；
- 权重、训练日志、开发集输出、极速 summary：[go2-542-dofacc-low](https://github.com/Mtrya/go2-stride/releases/tag/go2-542-dofacc-low)。
