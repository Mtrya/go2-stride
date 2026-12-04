# 收紧零指令偏航跟踪的三轴续训对照

[#191](https://github.com/Mtrya/go2-stride/issues/191) 检查加强停步时的偏航跟踪能否保住近期得到的运动段。起点为 #189 惩罚组第 60 次权重，原十路线中通过 10/12 个运动段和 3/22 个停步段。停步偏航超限 18 段，平移超限 2 段，两者同时超限 1 段。 [起点与逐足轨迹](scaled-flat-stance-duration.md)

## 配置与复跑

两组从 #189 的 `stance/policy-0060.pt` 开始，SHA-256 为 `be26d9c3cb28fcc16b76ef904c2163f713111995a85fc47df838b78b73ae532d`。使用 Ubuntu CPU、锁定的 Genesis 1.5.0 与 MuJoCo 4.1.0。两组均为种子 1、64 环境、24 步展开、60 次更新，各采样 92,160 条转移，每 20 次保存权重。两组各采到 8,240 个零指令步。沿用三轴采样、连续支撑惩罚与学习率。本轮两组实际配置的唯一差异是 `environment.stop_yaw_error_scale`。当三轴指令全为零时，实验组的偏航指数跟踪平方误差分母从 0.25 降到 0.025 (rad/s)²。非零指令仍用 0.25。 [Miki 等，S7 奖励](https://arxiv.org/html/2201.08117#S7) · [实际运行](https://github.com/Mtrya/go2-stride/actions/runs/47399984087)

使用原十条开发平地路线，逐段评分。停步偏航统计先取每个停步段后半程的绝对偏航速率中位数，再对各段取中位数。偏航超限阈值为 0.10 rad/s，平移超限阈值为 0.08 m/s。将归档中的 `run.py`、`stance.toml` 与起点 `policy-0060.pt` 放入同一目录。两个复核脚本也须放在同一目录。 [原评分器与路线](scaled-flat-ppo.md) · [原始归档](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-stop-yaw-cpu)

```bash
git switch --detach scaled-flat-stop-yaw-cpu
fixture=/path/to/stop-yaw-input
scratch=$(mktemp -d)
uv run --locked --extra genesis python "$fixture/run.py" "$fixture" "$scratch/result"
python /path/to/audit-stop-yaw.py "$scratch/result"
```

## 结果

70 条回放均完成且无摔倒，逐段判定由原始 CSV 复算。所有检查点均为 0/10 条完整路线。

| 权重 | 运动段 | 停步段 | 偏航超限 | 平移超限 | 停步偏航中位数（rad/s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 起点 | 10/12 | 3/22 | 18 | 2 | 0.219 |
| 对照 20 | 10/12 | 5/22 | 16 | 2 | 0.139 |
| 对照 40 | 4/12 | 0/22 | 22 | 2 | 0.448 |
| 对照 60 | 5/12 | 1/22 | 20 | 1 | 0.407 |
| 收紧 20 | 7/12 | 3/22 | 19 | 0 | 0.109 |
| 收紧 40 | 5/12 | 2/22 | 19 | 1 | 0.320 |
| 收紧 60 | 0/12 | 3/22 | 17 | 5 | 0.233 |

收紧组偏航中位数在三个检查点都低于同期对照，但第 20 次过停步阈值的段数比对照少。收紧组末期在左移左后足、右移左前足、组合后退左后足的最长支撑分别达到 5.16、5.50、5.52 s，起点分别为 0.16、0.70、1.12 s。

## 结论

收紧零指令偏航跟踪在本轮压低了部分残速，未同时保住走停和减少拖地。两组普通续训均出现运动退化。下一轮需量化并控制更新对已学会动作的影响，再检查停步是否改善。结论限于该起点和单种子 CPU 预算。 [主工单 #126](https://github.com/Mtrya/go2-stride/issues/126)
