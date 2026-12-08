# 极简奖励的分阶段训练：阶段 A 干净步态

[#463](https://github.com/Mtrya/go2-stride/issues/463) 要求停止在旧 35 点 `7×5` 权重上做 300 次补丁式微调，改用极简无冲突奖励在最新 `main` 底座上从零长程训练。[#446](https://github.com/Mtrya/go2-stride/issues/446) 的诊断是：15+ 个高权重微操项会把从零训练压进“原地冻结”吸引子，而温和课程上的从零训练能稳定学会行走与低档台阶。本记录覆盖阶段 A（干净步态与低中档越障），阶段 B（全速度与高难地形）随后补入。

## 配方

阶段 A 只保留 #463 列出的核心项，明确归零 `obstacle_swing_clearance`、`directional_progress`、`flat_sprint_tracking`、`lateral_stance_penalty`，`maneuver_fraction = 0` 且无高程噪声。

| 项目 | 取值 |
| --- | --- |
| 跟踪 | `tracking_linear = 2.0`、`tracking_yaw = 1.0` |
| 高度 | `base_height = 3.0`，目标在 `[0.17, 0.32] m` 采样 |
| 步态 | `foot_air_time = 0.4`、`hip_pos = 0.40`（lateral 0.5）、`stand_still = 0.8`、`feet_stumble = 0.25`、`diagonal_contact = 0.1`（默认） |
| 平滑与安全 | `upright = 0.5`、`action_rate = 0.01`、`torque = 0.01`、`fall = 2.0` |
| 增广 | `sagittal_augmentation = true` |
| 速度 | 指令 `[-0.6, 1.2] / [-0.4, 0.4] / [-1.2, 1.2] m/s`，混轴 |
| 地形 | `rough-development`：坡面 2–8°，台阶/障碍/起伏 15/25/40/55/70 mm，25% 下行 |
| 底座 | 挺拔站姿 `(0, 0.72, -1.42)`、站高目标 0.315 m、前进上限 2.8 m/s、160 点 `16×10` CNN |
| 预算 | 1024 环境 × 1000 次，rollout 24 步，种子 1 |

配置：[configs/stage-a-minimal-clean.toml](../../configs/stage-a-minimal-clean.toml)。复跑：

```bash
uv run --locked --extra genesis go2-genesis-train --device cuda \
  --config configs/stage-a-minimal-clean.toml --seed 1 --output runs/stage-a
MUJOCO_GL=egl uv run --locked python tools/eval_acceptance.py \
  runs/stage-a/policy-1000.pt /tmp/stage-a-dev --split dev --no-video
```

## 训练结果

阶段 A 在 Colab T4 上用时 2,622 s。末 100 次均值：reward 2.44，vx/vy/yaw RMSE 0.187 / 0.110 / 0.212，每次更新摔倒 0.48 次。

地形 crossing（平地、坡面、台阶、障碍、起伏、碎块）：`[0,0,0,0,0]`、`[83,81,82,99,4868]`、`[165,304,206,359,387]`、`[256,685,593,147,9]`、`[79,78,78,98,3229]`、`[80,82,86,151,2558]`。坡面、起伏、碎块都升到最高档；台阶最高档（70 mm）也通过 387 次；障碍最高档只有 9 次。地形课程没有卡在入门档，这是与 [#446](https://github.com/Mtrya/go2-stride/issues/446) 冻结配方最明显的差别。

## 平地复放

原生 MuJoCo，先 2 s 零指令再给 2 s 目标速度，取末 1 s：

| 指令 | 实测 vx | RMSE | 站高 |
| ---: | ---: | ---: | ---: |
| 0.40 | 0.597 | 0.201 | 0.327 |
| 0.60 | 0.792 | 0.199 | 0.329 |
| 0.90 | 1.031 | 0.145 | 0.331 |
| 1.20 | 1.322 | — | 0.330 |
| −0.75 | −0.000 | 0.750 | 0.324 |

200 控制步的接触统计：对角支撑（FL+RR / FR+RL）在 0.4 / 0.9 / 1.2 m/s 为 27.5/26.0%、29.0/30.0%、31.0/28.0%，四足着地 29.5/27.0/26.0%，四足腾空 0/0/1.5%，摆动足平均离地 34.0/41.9/43.4 mm（最小约 13 mm）。

侧视录像交独立视觉判读。第 600 次：0.4 与 0.9 m/s 已是清晰二拍对角小跑，但摆动离地偏低、躯干横向摇晃与点头明显，1.2 m/s 从静止起步会前足跟不上而前扑摔倒，视觉上显得蹲姿。第 1000 次：0.4、0.9、1.2 m/s 都是规整的对角小跑，摆动足离地约 3–5 cm、无拖脚或刮地，1.2 m/s 的起步前扑已消失；站立段确实静止、无漂移与微步。仍没有真正的四足腾空相（占空比约 0.5，属于贴地快 trot），横向滚动与站距偏宽仍在，但幅度稳定、不发散。视觉上比第 600 次更挺拔，实测站高 0.327–0.344 m，高于 0.315 m 目标。

## 开发集

未修改的 #372 套件，`--split dev --no-video`，**1/17**，仅 `stand` 通过。逐项原因：

| 用例 | 主要失败 |
| --- | --- |
| `walk-and-trot` | 0.40 m/s 段超调，vx RMSE 0.20（容差 0.15） |
| `six-directions` / `speed-change` | 前向与横移 RMSE、倒走为 0 |
| `height` | `base_height_command_unavailable`：用例要求 0.16 m，控制范围从 0.17 m 起 |
| `ramp` / `ramp-platform` | 跑完路线后摔倒（8.2 s / 11.0 s）；地形停步指标失败 |
| `stairs` | 接近段在 x=0.40、y=−0.43 处摔倒，路线未完成 |
| `obstacles` | 未摔倒，但路线未完成，停在地形外 |
| `rough` / `rubble` | 碎块跑完路线；停步时四足着地比例与抬脚次数失败 |
| `push-left` / `push-forward` | 扰动后的 vx 恢复失败 |

## 结论与下一步

1. 阶段 A 已越过“原地冻结”：平地对角小跑成立，0.4–1.2 m/s 都能走，坡面/台阶最高档都有成功 crossing。地形停步、扰动恢复与倒走仍未学会，其中地形停步是阶段 A 的设计内缺口（`maneuver_fraction = 0`）。
2. 低速段存在系统性约 +0.2 m/s 的超调，0.40 m/s 指令走成 0.60 m/s。这直接压掉 `walk-and-trot` 与所有地形接近段，需要在阶段 B 观察是否随更长的低中速训练收敛。
3. 高度指令完全没有被跟踪：目标 0.18–0.31 m 时实测都在 0.336–0.344 m。按 #463 的 `base_height = 3.0`，这一项的梯度相对跟踪奖励很小；开发集 `height` 用例还要求 0.16 m，低于 #463 规定的 0.17 m 下界，入口直接判不可用。这一点需要团队决定：是提高高度项权重、单列高度课程，还是更新 #372 的高度用例口径。
4. 阶段 B 按 #463 从 `policy-1000.pt` 续训：速度 `[-1.0, 2.8] / [-0.5, 0.5] / [-1.5, 1.5]`，地形拉到 `rough-development` 上限（台阶 120、障碍 130、起伏 120 mm），高程噪声 0.01/0.08/0.12 m 在 100 次更新内爬坡，`maneuver_fraction = 0.12`、`maneuver_stop_s = 2.0`，1800 次。配置见 [configs/stage-b-minimal-full.toml](../../configs/stage-b-minimal-full.toml)。

## 产物

- 权重与训练日志：[go2-463-stage-a](https://github.com/Mtrya/go2-stride/releases/tag/go2-463-stage-a)，`policy-1000.pt` SHA-256 `bb4a33a21981a8cdf181ca63f1c7f27d6bac42cc59d3f029fd80f08b8f5fef79`
- 开发集完整报告：同一 Release 的 `stage-a-dev.tar.gz`
- 原始数字：`stage-a-metrics.txt`
- 侧视录像：`stand.mp4`、`walk-0.4.mp4`、`walk-0.9.mp4`、`trot-1.2.mp4`
