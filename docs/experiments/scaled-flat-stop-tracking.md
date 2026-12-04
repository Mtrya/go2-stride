# 零指令平移跟踪与横移后停步

[#152](https://github.com/Mtrya/go2-stride/issues/152) 检查收紧零指令的平移跟踪能否减少停步残速，同时保留横移摆动。 [上一轮横移对照](scaled-flat-lateral-mirror.md)

## 配置与判据

两组均从 #150 普通 PPO 对照的 `control/policy-0020.pt` 初始化，SHA-256 为 `2a717a3e1526f176ec32a8d3e641509c861692206259643fe007d0f9141af4fa`。起点左右移均有四足完整摆动，但右移后停步平移残速为 0.108 m/s，后退后为 0.088 m/s，均高于 0.08 m/s；左移横向误差中位数为 0.107 m/s，略超 0.10 m/s 门槛。 [起点权重与轨迹](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-lateral-mirror-cpu)

使用 Ubuntu CPU、锁定的 Genesis 1.5.0 和 MuJoCo 4.1.0，各用种子 1、64 环境、24 步展开、30 次更新，共 46,080 条训练转移。每 10 次保存权重。两组只改变完全零指令时的平移跟踪平方误差分母，从 0.12 降至 0.025 m²/s²。此时在 0.08 m/s 附近，速度偏离零所损失的平移跟踪回报从约 0.10 增至 0.45。非零指令依旧用 0.12。以 #126 的原六条开发平地回放统计走后速度、左右摆动、滑移和完整路线通过数。 [全指令误差尺度的早期对照](flat-ground-linear-tracking-scale.md) · [实际运行](https://github.com/Mtrya/go2-stride/actions/runs/47332193505)

复跑时从实验归档取 `run.py` 和 `slip-05.toml`，与 #150 的起点 `policy-0020.pt` 放在同一目录。在实验标签的仓库根目录执行以下命令。

```bash
git switch --detach scaled-flat-stop-tracking-cpu
fixture=/path/to/stop-tracking-input
scratch=$(mktemp -d)
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 uv run --locked --extra genesis python "$fixture/run.py" "$fixture" "$scratch/result"
```

## 结果

两组实际配置仅零指令跟踪尺度不同，分别采到 3,380 和 3,464 个零指令步。所有 42 条固定回放跑完且无摔倒。速度、停步和足端判定已用 CSV 独立复算。

| 权重 | 完整路线 | 停步段 | 右移后平移残速（m/s） | 左移横向误差（m/s） | 右移左后足完整摆动 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 起点 | 2/6 | 11/14 | 0.108 | 0.107 | 5 |
| 对照 10 | 1/6 | 12/14 | 0.087 | 0.108 | 0 |
| 对照 20 | 2/6 | 11/14 | 0.099 | 0.112 | 0 |
| 对照 30 | 2/6 | 14/14 | 0.068 | 0.072 | 0 |
| 收紧 10 | 3/6 | 14/14 | 0.078 | 0.100 | 1 |
| 收紧 20 | 2/6 | 11/14 | 0.110 | 0.096 | 0 |
| 收紧 30 | 6/6 | 14/14 | 0.061 | 0.071 | 13 |

第 30 次实验权重是本轮唯一通过四向固定门槛的检查点。右移左后足接触滑速为 0.180 m/s，起点和同期对照分别为 0.195 和 0.244 m/s。右移左后足与左移右前足的完整摆动时长中位数均为 40 ms。两段代表录像及足端轨迹仍显示碎步。前进时两前足各有 55 次完整摆动，离地间隔中位数均为 100 ms，左后足为 540 ms。 [配置、权重、录像及复算脚本](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-stop-tracking-cpu)

## 结论

本轮单种子试验中，收紧组末权重同时保留了原评分器要求的四向摆动和停步，改善随检查点波动。可据此启动 #126 的三轴阶段。当前录像与摆动周期仍不足以通过自然步态验收，三轴、复杂地形及预留地形仍待验证。 [正式训练 #126](https://github.com/Mtrya/go2-stride/issues/126)
