# 高速转弯的横向速度过冲

[#434](https://github.com/Mtrya/go2-stride/issues/434) 检查纯本体和前视策略在直跑切入转弯后，横向误差来自偏航时的漂移、横移指令响应过量，还是两者耦合。

## 开发集基线

[#372](https://github.com/Mtrya/go2-stride/issues/372) 的 `speed-change` 用例先以 1.6 m/s 直跑 2 s，再保持前向指令并连续 2 s 给出横移 −0.30 m/s 和偏航 +0.90 rad/s。转弯后半程的横向 RMSE 门槛是 0.130 m/s。三份权重均通过 `running-stop`，也均只因这个横向门槛未通过 `speed-change`。

| 发布权重 | 横向 RMSE | 计分窗实测平均横向速度 |
| --- | ---: | ---: |
| 纯本体 Demo，`45cd2f51` | 0.251 m/s | −0.546 m/s |
| 固定 120 mm 前视第 50 次，`fd138e91` | 0.131 m/s | −0.415 m/s |
| 130 mm 姿态放宽支总计 700 次，`a0c31c0e` | 0.146 m/s | — |

前两行从各自发布包的 `speed-change/velocity.csv` 取索引 150 至 199，逐帧用机身坐标系的实测横向速度减去同帧指令。两组各 50 帧全向指令指定的一侧移动。末行取发布包 `eval-climb-relax.json` 中该分段的结果。该档案未包含这个用例的速度轨迹。三份归档的 SHA-256 均与 Release 记录一致。 [纯本体开发集](https://github.com/Mtrya/go2-stride/releases/tag/go2-preset-acceptance-dev) · [固定 120 mm 前视](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-120mm-stairs) · [700 次前视](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-grid-130-starthold)

700 次前视分支末轮配方的随机前进上限是 1.0 m/s，1.8 m/s 的锚点只采样直线。正在准备的 [#410 纯本体对照](https://github.com/Mtrya/go2-stride/issues/410) 也只有 2.0 m/s 直行锚点，随机前进上限为 0.90 m/s。两份配方都缺少这一速度段的联合指令。Margolis 等在 §3.3 按纵向速度和偏航速度的联合分布处理高速转弯的限制。他们单独采样横向速度。本试验用匹配分叉直接判断 Go2 的横向响应，再选择训练变更。 [Rapid Locomotion via Reinforcement Learning](https://journals.sagepub.com/doi/10.1177/02783649231224053)

## 匹配回放

用上表同一份发布权重逐个运行。开发用例的前缀、后续反向和停步、标准平地与评分窗口均取自现有验收。七个分支只更改高速转弯的指令，包括继续直行，原组合与其左右镜像，以及分别将横移、偏航清零的对应分支。脚本逐帧核对分叉前的机身、足端与力矩记录。

```bash
uv sync --locked
uv run --locked python tools/eval_running_turn.py \
  /path/to/checkpoint.pt runs/running-turn/first-replay
MUJOCO_GL=egl uv run --locked python tools/eval_running_turn.py \
  /path/to/checkpoint.pt runs/running-turn/videos --video
```

每个分支保存速度、足端、机身与关节 CSV。汇总记录权重 SHA-256、分叉前帧数、三轴跟踪误差及实测均值。计分窗未跑完的分支以 `null` 记录该窗结果。比较只偏航与直行的横向速度差，可以定位偏航伴随的横向移动。比较组合与只偏航的差，可以量化已有偏航时新增横移指令的效果。只横移与直行的差给出无偏航时的参照。两种转向符号都有记录。

Ruff 通过。读取纯本体发布 CSV 时，原组合的窗口指标、原因码和最差时刻全部复现。七路输出、提前终止和前缀不一致的处理使用回放替身验证。真实分叉回放、步态录像和训练对照仍待运行。后续训练候选用未改动的开发集检查回归，最终权重冻结后再跑预留集。
