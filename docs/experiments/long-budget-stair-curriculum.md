# #539 台阶速度/停步课程的长预算续训（#543）

对应 Issue：[#543](https://github.com/Mtrya/go2-stride/issues/543)。关联 [#536](https://github.com/Mtrya/go2-stride/issues/536) 的预算优先级、[#539](https://github.com/Mtrya/go2-stride/issues/539) 的部分成功结果，以及并行的 [#542](https://github.com/Mtrya/go2-stride/issues/542) `dof_acc` 单变量消融。本单只改训练预算与 checkpoint 间隔，不改奖励、观测、控制、地形、课程或验收阈值。

## 问题与方法

[#539](https://github.com/Mtrya/go2-stride/blob/main/docs/experiments/stairs-speed-stop-curriculum.md) 把台阶训练速度对齐到 0.45 m/s 并让台阶参与停步课程后，`stairs` 的 `approach` 已通过，但 400 次续训后 `terrain-stop` 仍失败：四足着地 14%、抬脚 8 次、水平速度 RMS 0.250 m/s。[#536 审计](https://github.com/Mtrya/go2-stride/blob/main/docs/research/reward-infra-audit.md) 把“先做预算与课程”列为下一步首位，因此本轮测试同一个配方在长预算下是否会让台阶停步收敛。

- 起点：`go2-539-stairs-speed/policy-0400.pt`，SHA-256 `7f7cacfd2f726823f85b7a044a48cfab19dd29077eccbddd0b149e59c48a15e4`。
- 配置：[`configs/perceptive-v2-stage-c-stairs-speed-long.toml`](../../configs/perceptive-v2-stage-c-stairs-speed-long.toml)，相对 #539 仅把 `iterations` 从 400 改为 2000、`checkpoint_every` 从 100 改为 200。配置 SHA-256 `6890e6e8f03d25936c8d72eba26d214dcf2bf11b9da5afe6bad38c00ace0b53b`，见 [environment.json](assets/long-budget-stair-curriculum/environment.json)。
- 预算：1024 envs、rollout 24、seed 1、2000 次更新，共 49,152,000 转移；训练墙钟 4049 s。
- 硬件/软件：RTX 5060 Ti 8GB；Python 3.13.14；`torch 2.15.0+cu132`；Genesis 1.5.0；MuJoCo 4.1.0。CUDA 冒烟先用 64 envs × 1 更新通过，再执行正式训练。
- 代码提交：`0480c31673cdab839b6f9590477c86c9530cdeb8`。

完整开发集对每个 200 次检查点复跑 `tools/eval_acceptance.py --split dev --no-video`；汇总见 [checkpoint-summary.csv](assets/long-budget-stair-curriculum/checkpoint-summary.csv)。

## 结果

| 检查点 | 开发集 | 地形组 | `stairs` | `approach/vx_rmse` | `terrain-stop` 速度 RMS | 四足着地 | 抬脚 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| #539 起点 0400 | 11/17 | 2/5 | 失败 | 0.110 | 0.250 | 14% | 8 |
| 0200 | 12/17 | 2/5 | 失败 | 0.118 | 0.130 | 24% | 3 |
| 0400 | 11/17 | 2/5 | 失败 | 0.111 | 0.221 | 12% | 8 |
| 0600 | 11/17 | 2/5 | 失败 | 0.086 | 0.239 | 0% | 8 |
| 0800 | 9/17 | 1/5 | 失败 | 0.096 | 0.137 | 16% | 3 |
| 1000 | 11/17 | 1/5 | 失败 | 0.094 | 0.217 | 8% | 7 |
| 1200 | 11/17 | 2/5 | 失败 | 0.082 | 0.177 | 32% | 5 |
| 1400 | 10/17 | 1/5 | 失败 | 0.096 | 0.105 | 52% | 4 |
| **1600** | **13/17** | **3/5** | 失败 | **0.084** | **0.0035** | **100%** | **0** |
| 1800 | 10/17 | 1/5 | 失败 | 0.103 | 0.016 | 100% | 0 |
| 2000 | 11/17 | 2/5 | 失败 | 0.112 | 0.019 | 100% | 0 |

最佳候选是 `policy-1600.pt`，SHA-256 `55b53f23a5baa563ed9b1737c57d298613beb411aa1a262802b3c4aef3a19f76`。它在开发集通过 13/17，分组为站立 3/3、速度/方向 4/4、高度 0/1、地形 3/5、扰动 3/4、操作 1/1、补充 1/1。相对 #539 起点，地形停步从 2/5 提升到 3/5，扰动与操作组也未退化。训练最高档台阶在 1600 次为 9729 crossing / 331 failure（0.034），低于 #539 的 0.074。

`stairs` 用例的 7 个评分段里，`approach`、`terrain-stop`、`left-oblique`、`finish`、`stand` 全部通过；唯一失败是 `right-oblique/vx_rmse = 0.1707 m/s`，目标 0.5 m/s 的容差为 0.15 m/s。也就是说，长预算确实解决了 #539 留下的台阶停步问题，但没有把右斜向速度误差压进阈值。

## 预留集与诊断对照

在同一当前代码上，对 `policy-1600` 和旧最佳阶段 C `policy-0900` 跑同一预留集与诊断用例：

| 权重 | 开发集 | 预留集 | `stairs-down` | `sprint-stop` |
| --- | ---: | ---: | --- | --- |
| 阶段 C `policy-0900` | 12/17 | 11/17 | 失败（`descent/vx_rmse`） | 通过 |
| #543 `policy-1600` | **13/17** | **12/17** | **通过** | **通过** |

`policy-1600` 的预留集失败项为 `height`、`stairs`、`obstacles`、`rubble`、`push-forward`、`extreme`；阶段 C 的预留集失败项为 `height`、`stairs`、`obstacles`、`rough`、`rubble`、`push-forward`、`extreme`。`policy-1600` 的 `stairs` 预留集仍失败，但原因转为台阶停步与 oblique 跟踪；开发集上的台阶停步已经完全通过。原始汇总见 [heldout-1600-summary.json](assets/long-budget-stair-curriculum/heldout-1600-summary.json) 与 [heldout-stage-c-summary.json](assets/long-budget-stair-curriculum/heldout-stage-c-summary.json)。

## 视觉核验

用 `policy-1600` 在开发集台阶场景录制三视角，见 [montage-stairs-1600-stop.png](assets/long-budget-stair-curriculum/montage-stairs-1600-stop.png)。这是停步命令窗口约 3.5 s 的帧：正面、侧面、后方都能看到机器人在台阶上，四足位于台阶表面，机身保持常规姿态，图中未见抬脚、摔倒或明显滑移。该视觉判断只描述图像；四足接触比例、抬脚次数和速度 RMS 来自 [dev-1600-summary.json](assets/long-budget-stair-curriculum/dev-1600-summary.json) 的逐帧指标。

## 判据核对与结论

1. `stairs` 整体通过、含 `approach` 与 `terrain-stop`：**未满足**。停步和 approach 均已通过，仅 `right-oblique/vx_rmse` 超过阈值 0.021 m/s。
2. 开发集 ≥ 12/17：**满足**，13/17。
3. 站立、速度/方向、地形停步不退化：**满足**。站立 3/3、速度/方向 4/4 与 #539 相同；地形 3/5 高于 #539 的 2/5。
4. 训练最高档台阶 failure/crossing 不高于 0.074：**满足**，0.034。

结论：长预算假设在 1600 次处得到支持，但它没有让 `stairs` 整项转绿。结果给出一个新的综合最佳候选：开发集 13/17、预留集 12/17、两项诊断全过，且台阶停步行为已可复现。按 [#492](https://github.com/Mtrya/go2-stride/issues/492) 的发布判据，`go2-demo` 默认权重仍不移动；剩余的右斜向速度误差已交 [#552](https://github.com/Mtrya/go2-stride/issues/552) 处理。

## 产物

- 权重与训练日志：[Release go2-543-long-budget](https://github.com/Mtrya/go2-stride/releases/tag/go2-543-long-budget)，含证据包 `go2-543-long-budget-evidence.tar.gz` 与单独的最佳权重 `policy-1600.pt`。
- 所有检查点的开发集汇总、最佳候选预留集/诊断、阶段 C 配对对照、环境与指标表：`assets/long-budget-stair-curriculum/`。
- 配置：`configs/perceptive-v2-stage-c-stairs-speed-long.toml`。本轮没有改动训练代码或验收代码。
- 本地验证：`ruff check .` 通过；`pytest tests/test_eval_acceptance.py tests/test_terrain_rewards.py` 10 passed。
