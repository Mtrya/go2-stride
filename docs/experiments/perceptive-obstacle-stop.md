# 前视策略的障碍停走课程对照

[#579](https://github.com/Mtrya/go2-stride/issues/579) 检查将离散障碍纳入已有停走课程，能否让 [#570](https://github.com/Mtrya/go2-stride/issues/570) 的前视策略在障碍上停稳，同时保住清障和其他运动能力。起点能完成开发障碍路线，途中停步时四足同时着地仅 6%。主要判据是同一路线原有停步窗口的四足接触、抬脚次数、关节速度和支撑足滑移，并复查清障和 21 项开发能力。 [起点复跑](perceptive-final-consolidation.md) · [事先登记的判据](https://github.com/Mtrya/go2-stride/issues/570#issuecomment-7561322346)

## 配置与复跑

训练用同一 Colab Tesla T4、Python 3.13.18、Genesis 1.5.0 和 PyTorch 2.15.0+cu132，源码为 `03754ee4509c3d850841b6afa38468cbd34d807b`，对应 [障碍课程开关 #576](https://github.com/Mtrya/go2-stride/pull/576)。两组用发布的 `policy-0600.pt`（SHA-256 `51649f1326415eb9ea4e6e24b9ef1e2f6018808697f7f3788acb5d5ebec8a275`）、seed 1、1,024 个环境和实际归档的 `dof_acc = 0.05`。两份配置只差 `terrain.maneuver_obstacles`，已有的动作序列比例为 12%，停步持续 3.5 s。独立选择地形和指令采样轴来自 Xiao 等的训练设置，本轮在进入地形后触发停走序列。 [输入权重](https://github.com/Mtrya/go2-stride/releases/download/go2-570-final/final-570.tar.gz) · [Xiao 等 § V-D](https://arxiv.org/html/2503.10484v1#S5.SS4)

将 [配对实验归档](https://github.com/Mtrya/go2-stride/releases/download/go2-570-final/go2-perceptive-obstacle-stop-pair.tar.gz) 传到干净的 Colab 运行时，并把发布的 `policy-0600.pt` 放到 `/content/go2-570-0600.pt`。取出源码归档、四份配置和两个脚本，依次执行资格检查和正式训练。资格检查每组 52 个环境、8 次更新，动作序列比例设为 100%。正式两组各跑 200 次 PPO 更新并保留第 100 和 200 次权重。

```bash
tar -xzf /content/go2-perceptive-obstacle-stop-pair.tar.gz -C /content \
    ./go2-obstacle-maneuvers-source.tar.gz ./control.toml ./obstacles.toml \
    ./qualify-control.toml ./qualify-obstacles.toml ./setup-and-qualify.sh ./run-obstacle-comparison.sh
bash /content/setup-and-qualify.sh
bash /content/run-obstacle-comparison.sh
```

验收用 Linux 本机 CPU、MuJoCo 4.1.0 和 [#574 的评估器](https://github.com/Mtrya/go2-stride/commit/a1097e925ca506b90f6a7e4840c1a25f9c259dc2)。开发障碍种子为 4919，六块最高 130 mm。回放在 2.30 s 切入 2 s 零指令，再恢复运动指令。四份权重都在 0.99–1.03 s 首次接触障碍。停步表取 `summary.json` 中 `results.obstacles.phases` 的 `terrain-stop` 指标，清障用首次四足越过最后一块远端的时间。

```bash
git switch --detach a1097e925ca506b90f6a7e4840c1a25f9c259dc2
evidence=/path/to/extracted-archive
for arm in control obstacles; do
    for step in 0100 0200; do
        uv run --locked python tools/eval_acceptance.py \
            "$evidence/go2-obstacle-comparison-$arm/policy-$step.pt" \
            "$evidence/replay-$arm-$step" --split dev --no-video
    done
    uv run --locked python tools/eval_acceptance.py \
        "$evidence/go2-obstacle-comparison-$arm/policy-0200.pt" \
        "$evidence/replay-$arm-extras" --split dev --no-video \
        --case stairs-down --case sprint-stop
done
```

## 结果

两组各完成 200 次更新、4,915,200 个环境步次。资格检查的障碍停步步次为对照 0、处理 372。正式训练分别为 0 和 26,590。四份检查点均用保存的权重复跑，四份开发障碍回放都完成路线且无摔倒。

| 组别与更新次 | 四足着地 | 抬脚次数 | 关节速度 RMS（rad/s） | 支撑足滑移 P95（m/s） | 清障时间（s） | 开发集 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 对照 100 | 2% | 10 | 2.283 | 0.356 | 7.74 | 16/21 |
| 处理 100 | 6% | 10 | 1.753 | 0.329 | 8.36 | 15/21 |
| 对照 200 | 2% | 12 | 2.910 | 0.522 | 7.86 | 17/21 |
| 处理 200 | 10% | 12 | 2.119 | 0.478 | 7.58 | 15/21 |

第 200 次处理组比同期对照早 0.28 s 清障，障碍停步的水平速度 RMS 从 0.137 降到 0.124 m/s。它仍有 12 次抬脚，离四足接触 ≥98%、零抬脚和支撑足滑移 P95 ≤0.06 m/s 的停稳判据有差距。它通过了对照第 200 次摔倒的障碍直行子项，但碎块直行仍偏出赛道，四挡冲坡摔倒，低摩擦用例和补充的下台阶速度跟踪也从通过转为失败。两组第 200 次都通过补充的冲刺后停步。

对照第 100 次通过全部四个地形直行子项。归档含这一权重的台阶、碎块侧视录像，录制时的速度 CSV 与固定验收对应回放一致。归档同时保留所有逐项验收结果、身体与足端轨迹、四份正式权重和训练日志。

## 结论

本次单种子配对中，加入障碍停走把第 200 次的四足同时着地从 2% 提高到 10%，并降低了关节速度和支撑足滑移。正式停稳判据和开发能力保留条件均未达到，因此保留原候选，预留集未用于此轮筛选。已有日志确认课程确实提供了停步指令。现有验收轨迹可定位重新抬脚和滑移发生时的接触状态。训练日志只汇报障碍停步指令步次。要检查策略是否见过同类接触状态，还需记录课程内的足端接触和位置。
