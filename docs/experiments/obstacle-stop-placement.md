# 前视候选的障碍停步位置诊断

[#596](https://github.com/Mtrya/go2-stride/issues/596) 检查前视候选在离散障碍上能否在特定接触状态停稳。已有课程对照确认训练采到了零指令，开发障碍仍反复抬脚。本轮保持候选、场景和前视不变，只变更从 0.45 m/s 接近到 2 s 零指令的切换时刻。若场内有完全停稳的窗口，就可以据实际失败位置设计后续采样。 [障碍停走课程](perceptive-obstacle-stop.md) · [原候选验收](perceptive-final-local-rerun.md)

## 复跑

用发布的 `full/policy-0400.pt`（SHA-256 `c53474fdd13bc56afd36e20f6b30fe5ecad297211f38c44cbb17c449890634e2`），在 Linux CPU、MuJoCo 4.1.0、Python 3.13.11 和 PyTorch 2.15.0+cu132 上运行主分支快照 `63021b56fe4990e7b85af45c54175c234dde336a`。正式验收固定开发、预留和两个补充用例。诊断只用种子 4919 的开发障碍，六块障碍最高 130 mm。在 0.40 s 以及 1.10–5.90 s 间隔 0.60 s 切入停步，另测连续前进四足清障后 0.50 s 的停点。零指令持续 2 s，后续转向及恢复段沿用正式用例。评分取后一秒，逐足记录世界坐标与碰撞接触。RLOC 指出非共面接触的稳定分析依赖接触力，本轮保留逐足状态，避免把平面支撑区作为停稳判据。 [候选权重](https://github.com/Mtrya/go2-stride/releases/tag/go2-570-local-rerun) · [RLOC 第 II 节](https://ihavoutis.github.io/publications/2022/2022TRO_gangapurwala.pdf#page=2)

```bash
git switch --detach 63021b56fe4990e7b85af45c54175c234dde336a
fixture=/path/to/extracted-archive
uv run --locked python tools/eval_acceptance.py \
    "$fixture/candidate-0400.pt" replay-dev --split dev --no-video
uv run --locked python tools/eval_acceptance.py \
    "$fixture/candidate-0400.pt" replay-held-out --split held-out --no-video
uv run --locked python tools/eval_acceptance.py \
    "$fixture/candidate-0400.pt" replay-extras --split dev --no-video \
    --case stairs-down --case sprint-stop
PYTHONPATH=src:. uv run --locked python "$fixture/replay_stop_placement.py" \
    "$fixture/candidate-0400.pt" replay-obstacle-stops
```

变更停步时刻前的速度和足端 CSV 与无停步前缀逐行相同。2.30 s 变体与正式障碍验收的速度、机身、足端三份 CSV 字节一致。

## 结果

当前 CPU 复跑的开发集为 20/21，障碍途中停步仍失败。预留集 17/21，下台阶和冲刺后停步两个补充项均过。发布扫描的开发集为 19/21，本轮同一权重的碎块通过。预留集总分相同，碎块由过变失，向前扰动由失变过。另计的开发 `extreme` 没有执行到满杆阶段，预留 `extreme` 通过。

| 零指令起点（s） | 入停时机身 x（m） | 四足着地 | 持续抬脚次数 | 支撑足滑移 P95（m/s） | 判定 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0.40 | 0.152 | 100% | 0 | 0.001 | 前段停稳 |
| 1.10 | 0.416 | 26% | 1 | 0.053 | 场内前沿以外，已碰到首块 |
| 1.70 | 0.682 | 86% | 1 | 0.013 | 未停稳 |
| 2.30 | 0.955 | 84% | 2 | 0.098 | 原正式停点，未停稳 |
| 2.90 | 1.202 | 100% | 0 | 0.001 | 场内停稳 |
| 3.50 | 1.442 | 100% | 0 | 0.002 | 场内停稳 |
| 4.10 | 1.688 | 0% | 14 | 0.928 | 持续调整和滑移 |
| 4.70 | 1.950 | 0% | 11 | 0.558 | 持续调整和滑移 |
| 5.30 | 2.246 | 0% | 1 | 0.001 | 右后足持续悬空 |
| 5.90 | 2.508 | 100% | 0 | 0.002 | 场内停步评分范围以外 |
| 6.92 | 2.952 | 100% | 0 | 0.001 | 四足清障后停稳 |

11 条回放都清过全路线且没有摔倒。2.90 s 和 4.70 s 的前一帧均是右前足、左后足接触，接触足的高度分别为 117/104 mm 和 117/108 mm。停步后的结果仍相差明显。5.30 s 停点关节速度 RMS 仅 0.019 rad/s，右后足在整个评分窗口离地约 44–46 mm。四足接触指标在这里分辨出了速度指标掩盖的悬足。

## 取舍

这份权重在开发障碍内有两个符合原判据的停点。正式失败与更靠后的高滑移窗口都值得采样。当前 Genesis 障碍停步开关复用 `start_x_m + 0.15` 单一触发，更靠后的停点缺少同类零指令触发。配对续训可固定零指令频率与时长，对比原触发和覆盖这些位置的触发，并按实际入停位置与足端接触检查暴露。正式验收沿用原命令和场景。

[权重、正式验收、11 条停步轨迹和复跑脚本](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-obstacle-stop-placement.tar.gz)
