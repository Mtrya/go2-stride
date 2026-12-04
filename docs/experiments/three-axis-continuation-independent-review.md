# 独立复跑 #165 三轴/四向配对续训的十条路线门控结论

关联 Issue：[#176](https://github.com/Mtrya/go2-stride/issues/176) · [#165](https://github.com/Mtrya/go2-stride/issues/165) · [#126](https://github.com/Mtrya/go2-stride/issues/126) · [#159](https://github.com/Mtrya/go2-stride/issues/159) · [#152](https://github.com/Mtrya/go2-stride/issues/152) · [#169](https://github.com/Mtrya/go2-stride/issues/169)

## 问题与判据

[#165](https://github.com/Mtrya/go2-stride/issues/165)（PR #168，已合入 `d75e997`）由队友 565136538 完成：从 #152 的 `policy-0030.pt` 出发，Ubuntu CPU、种子 1、64 环境、24 步展开、60 次更新，用四向对照与三轴组各保留第 20/40/60 次检查点，按同一十条开发平地路线逐段判定。结论是「少量三轴指令使前向组合一度产生同向三轴响应，未建立双向转向，也未保留完整四向走停；同预算四向对照也出现能力波动」。该结论直接决定 [#126](https://github.com/Mtrya/go2-stride/issues/126) 正式从零 GPU 三轴验收的配方取舍。

#165 记录虽写明「用原始 CSV 独立复算了全部 76 条回放」，但那是**同一 Ubuntu 环境、同一批评分脚本**的自复核。按 `AGENTS.md`「接手队友的结论时，从对应版本、数据、录像或轨迹独立复跑或判读，再与原结论对照」，需要第二个环境用团队可访问版本复跑。此外 [#169](https://github.com/Mtrya/go2-stride/issues/169) 已证明 #26 的地形课程续训让平地六路线从 6/6 退化到 2/6，#165 又显示即便只改指令分布、只练 60 次也有明显波动——两者合并指向「续训更新本身的能力稳定性」这一更基础的问题，值得先确认 #165 的结论在独立环境下成立。

**要回答的问题**：#165 的配对续训结论能否在独立 Windows CPU 环境、用团队可访问版本与已发布权重原样复现？

**四类关键判据**：

1. 起点 `policy-0030.pt` 原四向六路线门控 6/6 + 停步 14/14，但十条路线（含偏航/组合）下只有 6/10；
2. 四向对照第 20/40/60 次为 2/10、2/10、4/10，三轴组为 2/10、1/10、1/10；
3. 两组所有检查点都未通过纯左转、纯右转和组合路线；
4. 三轴组 ±0.4 rad/s 纯偏航指令下两向实测中位数仍为负（#165 记录 −0.091 至 −0.050 rad/s）；第 20 次前向组合 `(0.35, 0.18, 0.35)` 实测中位数 `(0.389, 0.280, 0.468)`，但左后足未完成摆动、停步段第 392 步摔倒。

**对照的作用**：同机同评估器复跑 #152 起点排除评估主机差异；复跑 6 个续训检查点验证结论本身；再用 #165 自带的 `audit-three-axis-continuation.py` 从原始 CSV 独立复算作为第二重交叉校验。分类判据（pass / fell / 分段通过 / 方向符号）要求逐位一致，数值判据报告最大偏差。

## 运行配置

- 源码：`main` `e93ab11739f631211a2c950681dcd44c7d9ae6eb`（`tools/run_scaled_flat_ppo.py` 的 `score(axes="all")` 与 `score_segments`）。
- 权重（全部下载后核对 SHA-256）：
  - 起点 `policy-0030.pt`，取自 Release [`scaled-flat-stop-tracking-cpu`](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-stop-tracking-cpu)，SHA-256 `4e2a4a97db9749599bbdabdbf032ad31b4b99a8f7323c69b969759a31b5c1e41`，与 #165 / #152 记录一致；
  - 6 个续训检查点取自 Release [`scaled-flat-three-axis-continuation-cpu`](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-three-axis-continuation-cpu) 的 `scaled-flat-three-axis-continuation.tar.gz`（9,416,880 bytes），`four/policy-{0020,0040,0060}.pt` 与 `three-axis/policy-{0020,0040,0060}.pt`。加载核对：Actor obs 45、Critic obs 48、`period_s=0.02`。
- 评估入口：`issue176_replay.py` 调用 `run_scaled_flat_ppo.score(checkpoint, output, "all", video=False)`，与 #165 `run.py` 完全相同的十条路线配方（8 个 MOTIONS + restart + change-direction，1 s 停步 + 6 s 运动 + 1 s 停步）。**只复跑 MuJoCo 回放，不重跑 Genesis 训练**。
- 环境：项目 CPU torch 2.15.0、MuJoCo 4.1.0、Windows 11；#165 原运行为 Ubuntu CPU。未使用 CUDA 覆盖层。
- 严格只用开发平地参数，不触碰 held-out 地形，不重训、不改训练配置。

## 结果

### 1. 七组十条路线的通过数逐位一致

| 权重 | #165 发布 | 独立复跑 | 判定 |
| --- | --- | --- | --- |
| `source`（`policy-0030.pt`） | 6/10 | 6/10 | 一致 |
| `four-policy-0020` | 2/10 | 2/10 | 一致 |
| `four-policy-0040` | 2/10 | 2/10 | 一致 |
| `four-policy-0060` | 4/10 | 4/10 | 一致 |
| `three-axis-policy-0020` | 2/10 | 2/10 | 一致 |
| `three-axis-policy-0040` | 1/10 | 1/10 | 一致 |
| `three-axis-policy-0060` | 1/10 | 1/10 | 一致 |

`comparison.json` 覆盖 7 组 × 10 路线 = 70 条回放，逐路线逐分段对照 `pass` / `fell` / `segment_pass` / `median` / `abs_error_median` / `complete_swings`：**所有分类结果一致**，全表最大数值偏差 `0.00162`（浮点/平台舍入量级）。#165 顶层 `summary.json` 的七项「十条路线全通过」门控均为 `false`，独立复跑同样全为 `false`。

**评估主机差异被排除**：Ubuntu CPU → Windows CPU 未改变任何通过/摔倒/方向判定。

### 2. 四类关键判断全部复现

- **通过路线集合**：起点为 forward / backward / left / right / restart / change-direction（6 条）；四向 60 次为 forward / backward / right / restart（4 条）；三轴 60 次仅 right（1 条）。与 #165 记录「前、后、左、右、再起步、换向」「前、后、右、再起步」「右」逐项一致。
- **纯偏航两向实测中位数始终为负**：三轴 20 为 `(−0.0624, −0.0541)`、40 为 `(−0.0907, −0.0867)`、60 为 `(−0.0546, −0.0503)` rad/s，范围与 #165 记录的 −0.091 至 −0.050 一致。
- **前向组合的一度同向响应与随后失败**：三轴 20 在 `(0.35, 0.18, 0.35)` 下实测中位数 `(0.3889, 0.2802, 0.4683)`，与 #165 的 `(0.389, 0.280, 0.468)` 一致；但左后足 RL 完整摆动 **0 次**（FL 4 / FR 16 / RR 40），并在第 392/400 步摔倒。起点及其余检查点在前向组合同样失败（审计输出 `median=null`）。
- **两组所有检查点都未通过纯左转、纯右转和组合路线**：独立复跑与审计复算均一致。

### 3. 第二重交叉校验

用 #165 Release 自带的 `audit-three-axis-continuation.py` + `audit-lateral-mirror.py` 从原始 CSV 复算，退出码 0，全部断言通过：

- 两组训练各 60 次、每次 1,536 条转移、共 92,160 条；四向组曝光 `stop 6925 / forward 22728 / backward 20144 / left 20554 / right 21809`，无偏航与组合；三轴组 `stop 7351 / turn_left 5080 / turn_right 5680 / combined 6604`；摔倒/数值终止分别 21 与 24 次。与 #165 记录一致。
- 起点四向参考复核 6/6 路线、14/14 停步段、8/8 运动段；十个门控阶段的通过路线集合、停步/运动段计数与 #165 发布值一致。

## 结论

**证据支持的判断**：#165 的配对续训结论在独立 Windows CPU 环境、用团队可访问版本与已发布权重**完整复现**。7 组 70 条回放的分类判定逐位一致，最大数值偏差 0.00162；四类关键判断（通过数、通过集合、偏航方向、前向组合响应与左后足 0 摆动 + 摔倒）全部成立。这排除了「结论来自特定评估主机或某次脚本运行」的可能，#165 关于「单种子 CPU 预算内，少量三轴指令未建立双向转向、也未保留完整四向走停；同预算四向对照也有波动」的结论可作为 #126 配方取舍的依据。

**综合推论（明确标为推测，需下一轮验证）**：把 #165（只改指令分布、60 次续训，四向对照 2–4/10、三轴 1–2/10）、#169（9 级地形课程 600 次续训，平地六路线 6/6→2/6）与 #173（55 mm 障碍碰障后策略停摆）合并看，「续训更新本身导致既有能力波动或遗忘」是跨配方、跨预算反复出现的现象，而非三轴指令分布或地形课程独有的副作用。这支持 #126 保留「正式从随机初始化的 GPU 三轴验收」路线，也提示任何续训方案都应把「原能力保留」作为与「新能力习得」并列的显式门控。**但本单只复跑已有权重，没有新训练，不能证明该推论，也不能区分是学习率、PPO 更新方差、指令分布还是奖励结构主导。**

**适用条件与边界**：

- 结论只针对 #165 这一 CPU 预算（64 环境 × 24 步 × 60 次）、种子 1、单种子与该十条路线门控；不构成第二个训练种子，也不构成主交付全向策略验收。
- 本单不重训、不改配置、不触碰 held-out、极端大杆量与实时遥控（属 #27），不宣告主交付达标。
- 独立复跑验证的是「结论可复现」，不是「结论支持更广的主张」；#165 自身已把结论限制在单种子 CPU 预算内，本单沿用该边界。

**建议后续（另开执行 Issue）**：在 #126 正式 GPU 从零验收中，把「起点四向走停能力保留」与「偏航/组合习得」设为两个独立判据并在每个检查点同时报告；若续训路线继续，先做「学习率/PPO 更新幅度」单因素对照，定位能力波动来源。

## 复跑与产物

Release [`three-axis-continuation-independent-review`](https://github.com/Mtrya/go2-stride/releases/tag/three-axis-continuation-independent-review) 的 `results.tar.gz` 含：`replay/` 下 7 组各 10 路线的 `summary.json`、逐路线轨迹与足端 CSV（148 个文件）、`comparison.json`（70 条回放逐位对照）、`audit-log.txt`（#165 审计脚本从原始 CSV 复算的输出）、`checkpoints.sha256`、`issue176_replay.py` / `issue176_compare.py` / `run.sh` 与 `manifest.json`。

```bash
# 输入：Release scaled-flat-three-axis-continuation-cpu 的 tar.gz
# 起点：Release scaled-flat-stop-tracking-cpu 的 policy-0030.pt
python issue176_replay.py <release-root> <policy-0030.pt> replay
python issue176_compare.py <release-root> replay comparison.json
python audit-three-axis-continuation.py <release-root>   # 第二重校验
```

`issue176_replay.py` 直接复用仓库 `run_scaled_flat_ppo.score(axes="all")`，与 #165 `run.py` 同一评分器；`issue176_compare.py` 对 7 组 × 10 路线逐位比较分类判据与数值字段，并输出全表最大偏差。所有输入均为团队可访问的已发布产物，另一位成员可按记录复跑。
