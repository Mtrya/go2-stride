# 台阶斜向命令采样短预算对照（#552）

对应 Issue：[#552](https://github.com/Mtrya/go2-stride/issues/552)。关联 [#543](https://github.com/Mtrya/go2-stride/issues/543) 的最佳候选与剩余缺口。

## 问题与方法

#543 的 `policy-1600.pt` 开发集 13/17、预留集 12/17，台阶 `approach` 与 `terrain-stop` 都已通过，整项只差 `right-oblique/vx_rmse = 0.171 m/s`（阈值 0.15）。本轮检验一个配置级假设：提高三轴组合命令的采样比例，能否在不改奖励或阈值的情况下把这段误差压进阈值。

- 起点：`policy-1600.pt`，SHA-256 `55b53f23a5baa563ed9b1737c57d298613beb411aa1a262802b3c4aef3a19f76`。
- 主配方：[`configs/perceptive-v2-stage-c-stairs-oblique.toml`](../../configs/perceptive-v2-stage-c-stairs-oblique.toml)，相对 #543 只把 `command_mode_weights` 从 `[6, 6, 4, 6, 4]` 改为 `[6, 6, 4, 6, 8]`；预算 400 次、1024 envs、seed 1、每 100 次存点。配置 SHA-256 `28036a9b56f5bcbe1a706e7bdc121c8c484aa84661fbebd34738ddd97dcb5fca`。
- 短探针：[`configs/perceptive-v2-stage-c-stairs-oblique-50.toml`](../../configs/perceptive-v2-stage-c-stairs-oblique-50.toml)，其余相同但只跑 50 次，配置 SHA-256 `344e3b90f8c0614a25480b2783846eafb9913203227f0c2a604b4772d3195156`。
- 本机 RTX 5060 Ti、`torch 2.15.0+cu132`、Genesis 1.5.0；CUDA 冒烟通过后才跑正式训练。
- 每个检查点用 `tools/eval_acceptance.py --split dev --no-video` 复评；候选另跑预留集与 `stairs-down`/`sprint-stop` 诊断。

## 结果

| 检查点 | 开发集 | 地形组 | `stairs` | `right-oblique/vx_rmse` | 停步四足着地 | 停步抬脚 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| 起点 `policy-1600` | **13/17** | **3/5** | 失败 | 0.171 | 100% | 0 |
| 斜向 0050 | 10/17 | 0/5 | 失败 | — | 0% | 12 |
| **斜向 0100** | 12/17 | 3/5 | **通过** | **0.079** | **100%** | **0** |
| 斜向 0200 | 11/17 | 2/5 | 失败 | 0.243 | 0% | 1 |
| 斜向 0300 | 12/17 | 2/5 | 失败 | 0.104 | 88% | 1 |
| 斜向 0400 | 10/17 | 1/5 | 失败 | 0.168 | 100% | 0 |

汇总见 [checkpoint-summary.csv](assets/stair-oblique-command-mix/checkpoint-summary.csv)。

0100 是唯一让开发集 `stairs` 整项转绿的检查点：7 个评分段全部通过，`right-oblique/vx_rmse` 从 0.171 降到 0.079，停步仍保持四足着地 100%、零抬脚。但它相对起点丢掉 `extreme`、`low-friction`、`rubble` 三项，开发集降到 12/17。

进一步核对排除了它作为交付候选：

- 预留集 12/17，但地形组只有 1/5，`stairs` 大幅失败，包含摔倒、路线未完成、approach/finish/stand 跟踪失败；见 [heldout-0100-summary.json](assets/stair-oblique-command-mix/heldout-0100-summary.json)。
- 诊断用例中 `stairs-down` 失败、`sprint-stop` 通过；见 [diag-0100-summary.json](assets/stair-oblique-command-mix/diag-0100-summary.json)。
- 50 次短探针更差：开发集 10/17、地形组 0/5，`stairs` 停步退化，预留集台阶摔倒；见 [dev-0050-summary.json](assets/stair-oblique-command-mix/dev-0050-summary.json) 与 [heldout-0050-summary.json](assets/stair-oblique-command-mix/heldout-0050-summary.json)。

## 结论

全局提高三轴组合命令采样比例不是可靠的修复：它能在 100 次处把开发集台阶误差压进阈值，但同时造成多项地形与诊断退化，且预留集台阶失败。按 #552 判据，本轮**未交付合格候选**；继续调大或延长同一机制没有依据。

当前综合最佳仍是 #543 的 `policy-1600.pt`（开发集 13/17、预留集 12/17），`go2-demo` 默认权重不移动。下一步应改为台阶局部机制：只在台阶场景生成接近验收的右斜向命令，或给台阶斜向跟踪单独的训练信号，而不是改变全地形命令分布。验收阈值未改。

## 产物

- 权重与训练日志：[Release go2-552-stair-oblique](https://github.com/Mtrya/go2-stride/releases/tag/go2-552-stair-oblique)，含证据包与 0100 权重。
- 配置、环境、5 个开发集汇总、两个候选的预留集/诊断汇总、起点对照：`assets/stair-oblique-command-mix/`。
- 本地验证：`ruff check .` 与目标 pytest 通过；训练前后 `check_init_policy` 报告配置兼容。
