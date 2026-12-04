# 零指令偏航平方惩罚的三轴续训对照

[#197](https://github.com/Mtrya/go2-stride/issues/197) 检查全零指令时增加偏航速率平方惩罚，能否降低启动偏航并保住已有的运动和停步。#195 在 Genesis 和 MuJoCo 均复现启动超限。在 0.20–0.40 rad/s 范围内，已有指数跟踪项的斜率随误差增大而减小。参照 Miki 等对静止偏航的独立处理，以及 Aractingi 等对速度跟踪使用平方误差，本轮保留原指数项，只在全零指令上加平方惩罚。 [双模拟器诊断](scaled-flat-zero-start.md) · [Miki 等 S7](https://arxiv.org/html/2201.08117#S7) · [Aractingi 等](https://www.nature.com/articles/s41598-023-38259-7)

## 方法与复跑

两组均使用 #189 的 `stance/policy-0020.pt`，SHA-256 为 `ae883214a88fbb3c077552601466ff3b9656652ddf7960f35c7dff97037f15d5`。使用 Ubuntu CPU、锁定的 Genesis 1.5.0 和 MuJoCo 4.1.0，种子 1，64 个环境、24 步展开、60 次更新，每 20 次保存权重。两组各采到 92,160 条转移，其中 8,240 条为全零指令。实际 Actor 学习率均为 1.25 × 10⁻⁵，零指令偏航指数项的分母均为 0.025 (rad/s)²。唯一组间差异为 `stop_yaw_rate_cost` 取 0 或 2.0。两个奖励分支测试通过，覆盖纯偏航、纯横移和全零输入。 [起点](scaled-flat-stance-duration.md) · [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47409395634)

按原判据评估十条 MuJoCo 开发平地路线，同时在 Genesis 复放全程零指令、前进后停步、左移后停步和名义关节角。启动偏航取 0.5–1.0 s 的绝对速率中位数。Genesis 运动后取 7.5–8.0 s，MuJoCo 停步通过率按原路线全段评分，保留双端原始轨迹。把起点权重、`run.py`、`transfer_replay.py`、`quarter-actor.toml` 与 `source-sha256.txt` 放在同一目录。两个复核脚本也应放在同一目录。 [原判据](scaled-flat-ppo.md) · [权重与复跑归档](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-zero-yaw-cost-cpu)

```bash
git switch --detach scaled-flat-zero-yaw-cost-cpu
fixture=/path/to/zero-yaw-cost-fixture
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c source-sha256.txt)
uv run --locked --extra genesis python "$fixture/run.py" "$fixture" "$scratch/result"
python /path/to/audit-zero-yaw-cost.py "$scratch/result"
```

## 结果

两组均跑满预算，训练和 70 条 MuJoCo 回放均无摔倒。另复算 28 条 Genesis 回放中的启动和末段偏航。启动偏航单位为 rad/s。

| 权重 | 完整路线 | 运动段 | 全部静止段 | 运动后停步 | Genesis 启动偏航 | MuJoCo 启动偏航 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 起点 | 2/10 | 10/12 | 13/22 | 3/12 | 0.042 | 0.076 |
| 对照 20 | 0/10 | 11/12 | 2/22 | 2/12 | 0.090 | 0.122 |
| 对照 40 | 0/10 | 10/12 | 3/22 | 3/12 | 0.146 | 0.187 |
| 对照 60 | 0/10 | 10/12 | 5/22 | 5/12 | 0.225 | 0.239 |
| 平方惩罚 20 | 0/10 | 11/12 | 2/22 | 2/12 | 0.085 | 0.112 |
| 平方惩罚 40 | 0/10 | 9/12 | 3/22 | 3/12 | 0.157 | 0.199 |
| 平方惩罚 60 | 0/10 | 7/12 | 5/22 | 5/12 | 0.187 | 0.213 |

两组第 60 次时，Genesis 前进后偏航为 0.279 和 0.229 rad/s，左移后为 0.249 和 0.212 rad/s。平方惩罚降低了这两段的偏航，四个值仍高于 0.10 rad/s 门槛。

同期对照与 #193 小步长组的有效配置一致。两次作业的首批指令计数一致，但奖励和 RMSE 已有约 10⁻⁷ 级差异，第 20 次 MuJoCo 停步结果分别为 2/22 和 13/22。两次作业使用独立的 CPU 运行环境，无法从现有产物进一步归因。训练结论使用本轮同期配对。

## 结论

这组单种子对照中，平方惩罚降低了第 60 次的两端启动偏航，仍超门槛。运动后通过段数与同期对照相同，运动段少通过三个。当前结果不支持按本权重扩大该惩罚的训练预算。本轮使用的可选奖励和临时测试保存在实跑标签。 [主工单 #126](https://github.com/Mtrya/go2-stride/issues/126)
