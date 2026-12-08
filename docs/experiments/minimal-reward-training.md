# 极简奖励的分阶段训练：阶段 A 干净步态与阶段 B 全速度

[#463](https://github.com/Mtrya/go2-stride/issues/463) 要求停止在旧 35 点 `7×5` 权重上做 300 次补丁式微调，改用极简无冲突奖励在最新 `main` 底座上从零长程训练。[#446](https://github.com/Mtrya/go2-stride/issues/446) 的诊断是：15+ 个高权重微操项会把从零训练压进“原地冻结”吸引子，而温和课程上的从零训练能稳定学会行走与低档台阶。本记录覆盖阶段 A（干净步态与低中档越障）与阶段 B（全速度与高难地形）；阶段 C 的高度与地形停步精调正在进行。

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

## 阶段 B：全速度与高难地形

配置 [configs/stage-b-minimal-full.toml](../../configs/stage-b-minimal-full.toml)：速度 `[-1.0, 2.8] / [-0.5, 0.5] / [-1.5, 1.5] m/s`；地形台阶 20/45/70/95/120 mm、障碍 20/50/80/105/130 mm、起伏 20/45/70/95/120 mm，25% 下行；高程噪声 0.01/0.08/0.12 m 在 100 次更新内爬坡；`maneuver_fraction = 0.12`、`maneuver_stop_s = 2.0`；其余奖励与阶段 A 相同。

训练分两段：第一段 1024 环境 × 1,000 次，用时 2,622 s；原 T4 会话在第 1,087 次被回收，`/content` 清空。第二段在新的 L4 会话从 `policy-1000.pt` 续训 800 次，用时 1,619 s。合计等效 1,800 次，中间有一次优化器状态重置。第二段末 100 次均值：reward 2.449，vx/vy/yaw RMSE 0.284 / 0.096 / 0.195，每迭代摔倒 1.03 次。

最终 `policy-0800` 在开发集退化到 1/17（走完后零指令停不住），因此候选选 **`policy-0600`（等效约 1,600 次）**。检查点扫描：0300/0400/0700 为 7/17，0500/0600 为 8/17。

平地复放（2 s 零指令后 2 s 指令，取末 1 s）：

| 指令 | 0.40 | 0.60 | 1.20 | 1.60 | 2.00 | 2.40 | 2.80 | −0.75 | −1.00 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 实测 | 0.401 | 0.615 | 1.234 | 1.620 | 1.934 | 2.128 | 2.236 | −0.887 | −0.986 |

阶段 A 的低速超调（0.4 → 0.60）收敛到 +0.001；倒走从 0 变成 −0.89/−0.99。2.0 m/s 以上受速度上限约 2.24 m/s 限制。接触统计：0.4/0.9/1.2/2.0 m/s 对角支撑 19.5/21.0%、27.0/27.0%、30.5/29.0%、32.0/31.5%，四足腾空 0/0/0/5.0%，摆动足平均离地 25.6/26.1/28.1/32.1 mm。三视角录像交独立视觉判读：三个速度都是左右对称的对角小跑；2.0 m/s 每步有约 20–40 ms 的真实腾空相，落地稳定、直线、不摔；足印在髋/肩正下方，无外展或交叉，躯干滚动有界。

开发集 **8/17**：`stand`、`stop-after-lateral`、`stop-after-yaw`、`walk-and-trot`、`running-stop`、`speed-change`、`six-directions`、`push-left`（站立 3/3、速度与方向 4/4）。补充诊断 `sprint-stop` 通过，`stairs-down` 只差 `descent/vx_rmse`、能下台阶不摔。

地形课程与失败点：

- 坡面、连续起伏、碎块、低摩擦、高摩擦都**跑完路线**，只差地形停步指标：零指令后四足着地比例 0.18–0.54、仍有 4–10 次抬脚。坡面/起伏的停步水平速度已降到 0.05–0.14 m/s。
- 台阶：不摔，但停在第一级 120 mm 立面（最终 x=0.62），路线未完成。训练侧台阶 120 mm 最高档通过 868 次。
- 障碍：不摔，路线未完成（最终 x=2.09）；训练侧障碍 130 mm 最高档通过 351 次。
- `height` 仍报 `base_height_command_unavailable`（用例要求 0.16 m，控制范围从 0.17 m 起），且目标 0.18–0.31 m 时实测都在 0.320–0.324 m——高度指令没有被跟踪。
- `push-forward` 败在冲量跟踪与结束站立，`extreme` 在 2.6 s 摔倒。

共同缺口是**地形停步**：只要零指令后能四足静止，坡面/起伏/碎块/低摩擦/高摩擦五项就能转成通过。阶段 B 的 `maneuver_fraction = 0.12` 产生的停步样本还不足以压过“继续踏步保持平衡”的局部策略。

## 阶段 C：高度与地形停步精调

按 [#463](https://github.com/Mtrya/go2-stride/issues/463) 的决策口径，从 `policy-0600` 做了一次定向精调（[configs/stage-c-height-stop.toml](../../configs/stage-c-height-stop.toml)）：`base_height_range_m = [0.16, 0.32]`、`base_height = 7.0`、`stand_still = 1.0`、`maneuver_fraction = 0.15`，其余不变，500 次。续训兼容由 PR [#475](https://github.com/Mtrya/go2-stride/pull/475) 放宽：请求的高度范围可以包含检查点范围。

检查点扫描：0100 7/17、**0200 9/17**、0300 9/17、0400 8/17、0500 7/17。候选 `policy-0200`（SHA-256 `35d58f54…b44bfdb`）通过 `stand`、`stop-after-lateral`、`stop-after-yaw`、`walk-and-trot`、`running-stop`、`speed-change`、`six-directions`、`push-left`、`low-friction`；补充诊断 `stairs-down` 与 `sprint-stop` 都通过。

高度开始部分跟踪：目标 0.18/0.24/0.27/0.31 m 实测 0.288/0.298/0.303/0.310 m，`rise` 段通过，蹲下与低姿行走仍差约 0.10 m。坡面、起伏、碎块、高摩擦、障碍都跑完路线，仍只差地形停步；台阶仍停在 120 mm 第一级。

代价是低速步态：三视角录像里 1.2/2.0 m/s 干净对称、2.0 m/s 有 20–40 ms 腾空，但 0.4 m/s 退化成四拍爬行——四足同时着地 0.675、对角支撑仅 14%，脚尖刮地、后足外展。更严格的 `stand_still` 与停步暴露把低速拉向“保持支撑”的局部解。因此这个候选没有冻结为最终策略。

## 阶段 D：只改高度的隔离验证

为了把高度改动与停步改动分开，从同一个 `policy-0600` 起一个只改高度的 300 次精调（[configs/stage-d-height-only.toml](../../configs/stage-d-height-only.toml)）：`base_height_range_m = [0.16, 0.32]`、`base_height = 7.0`，`stand_still` 与 `maneuver_fraction` 保持阶段 B 的 0.8 / 0.12，其余不变。

检查点 0100/0200/0300 都是 **7/17**；候选 `policy-0200`（SHA-256 `b7e0c9d8…fffb2835`）通过 `stand`、`stop-after-lateral`、`stop-after-yaw`、`walk-and-trot`、`running-stop`、`six-directions`、`push-left`，`speed-change` 只差 `turn-running/vy_rmse`；补充诊断 `stairs-down` 与 `sprint-stop` 都通过。

高度部分跟踪：0.18/0.24/0.27/0.31 m 指令实测 0.293/0.297/0.300/0.304 m；`crouch`/`low-walk` 的高度 RMSE 约 0.13 m，`rise-while-walking` 0.044 m。坡面、起伏、碎块、低/高摩擦都跑完路线，仍只差地形停步；台阶停在 120 mm 第一级。

关键负结果是低速步态：三视角录像里 0.4 m/s 仍是快速拖步的四拍爬行，离地低、脚尖刮地，缺少周期性摆动屈腿与对角配合。接触统计从阶段 C 的 67.5% 四足着地降到 44%，但仍不是可用的小跑。`stand_still`/`maneuver_fraction` 已保持阶段 B，退化仍出现，说明问题来自高度项/高度范围本身。对比之下，阶段 B 的 `policy-0600` 在 0.4 m/s 是干净的对称对角小跑，只是高度不跟踪。

结论：用 `base_height` 权重（6–8）加放宽高度范围的直接方式，会把低速步态拉向四拍爬行；继续加大权重预计只会更差。高度控制需要解耦的做法（只在蹲起/高度指令样本上更新，或单独的高度条件模块），不应继续在主策略上加权。

## 演示入口

零参数 `uv run go2-demo` 现在默认解析到最新的、带 `go2-demo.json` 标记的 GitHub Release。阶段 G 的候选 `policy-0200` 已加标记并实测：解析到 `go2-463-stage-g`、校验 SHA-256、在六类地形上跑通冒烟；此前的标记在阶段 B 的 `policy-0600` 上。阶段 C/D/E 的候选没有加标记，因为低速步态不达标或整体不优于阶段 B。

## 阶段 E：只拉停步旋钮的隔离验证

从阶段 B 候选再起一个只改停步的 300 次精调（[configs/stage-e-stop-only.toml](../../configs/stage-e-stop-only.toml)）：`stand_still = 1.0`、`maneuver_fraction = 0.15`，`base_height = 3.0` 与高度范围 `[0.17, 0.32]` 保持阶段 B。

检查点 0100 7/17、0200/0300 **8/17**；候选 `policy-0200`（SHA-256 `0a00b0d6…3018bac3`）的通过项与阶段 B 相同，`sprint-stop` 通过，`stairs-down` 仍差 `descent/vx_rmse`。三视角录像确认 0.4 m/s 仍是干净对角小跑，1.2/2.0 m/s 干净、挺拔、稳定——停步旋钮没有破坏低速步态。

但五项地形仍全部失败于 `terrain-stop`：坡面四足着地 0.20、起伏/碎块 0.00、低摩擦 0.80、高摩擦 0.14，抬脚 1–8 次。起伏/碎块的停步阶段水平速度只有 0.011–0.015 m/s、关节速度 0.032、滑移 0.002，机器人已经停住；`feet.csv` 显示前足接触、后足悬空 8–53 mm，是前/后分载站姿而不是继续行走。`stand_still` 的未支撑惩罚在 2 s 窗口里没能把后足放回地面。详见 Insight [#479](https://github.com/Mtrya/go2-stride/issues/479)。

结论：在 #463 允许的 `stand_still`/`maneuver_fraction` 区间内继续加权收益很小；下一步应转向停步动作本身（更长的停步窗口、停步后半段单独惩罚未支撑足，或前/后足同时触地的塑形项），这会引入新的训练项，需要负责人确认约束。

## 阶段 F：把台阶与障碍固定在最高档

阶段 B–E 的最高档台阶/障碍只在课程里占一小部分，训练侧通过次数不足以推动开发集路线。阶段 F 从阶段 B 候选 `policy-0600` 续训 300 次，只把台阶与障碍各一半环境固定在最高档（`stair_fixed_max_fraction = 0.50`、`obstacle_fixed_max_fraction = 0.50`，[configs/stage-f-stairs-obstacles.toml](../../configs/stage-f-stairs-obstacles.toml)），其余保持阶段 B，观察最高档暴露本身能否解决 120 mm 台阶与 130 mm 障碍。

检查点 0100/0200 7/17、0300 8/17；0300 的通过项与阶段 B 相同。训练末次最高档 crossings 达到台阶 117 次、障碍 404 次。

开发集的关键变化在障碍：F200 与 F300 都跑通障碍路线（`route_completed=true`，F300 在 9.58 s 达成四足离地），最终 x 从阶段 B 的 2.09 m 推到 3.76/3.98 m；剩余失败项只是 `approach/vy_rmse` 与停步指标。台阶仍停在第一/二级：F200 上到第一级（终点 z=0.44 m）但未继续，F300 退回第一级前（x=0.56 m、z=0.33 m），路线未完成；坡面、起伏、碎块与低/高摩擦仍只差地形停步。

结论：最高档暴露足以让策略学会 130 mm 障碍路线，但没有解决 120 mm 台阶。开发集 `stairs` 用例的接近段速度是 0.45 m/s，而阶段 B–F 的 `stair_crossing_speed_m_s` 都是 0.34；阶段 G 只改这一项验证接近速度假设。

## 阶段 G：台阶接近速度 0.45 m/s 的隔离验证

阶段 F 解决了障碍路线，但台阶仍停住。开发集 `stairs` 用例的接近段是 0.45 m/s，而阶段 B–F 的 `stair_crossing_speed_m_s` 都是 0.34。阶段 G 从阶段 F 的 `policy-0300` 续训 300 次，唯一变量是把 `stair_crossing_speed_m_s` 提到 0.45（[configs/stage-g-stairs-speed.toml](../../configs/stage-g-stairs-speed.toml)），其余保持阶段 F。

检查点扫描：0100 8/17、**0200 10/17**、0300 9/17。候选 `policy-0200`（SHA-256 `1a84bd8437ffe2bc7ad6e22d9f93bb2cdcdcfb7f3760a9167fdedf7960a8d350`）通过 `stand`、`stop-after-lateral`、`stop-after-yaw`、`walk-and-trot`、`running-stop`、`speed-change`、`six-directions`、`push-left`、`push-forward`、`low-friction`；补充诊断 `stairs-down` 与 `sprint-stop` 都通过。这是目前开发集的最好成绩（阶段 C 9/17、阶段 B 8/17）。

台阶速度假设不成立：0200 停在第一级前（终点 x=0.39 m、z=0.34 m），0300 也在第一级前（x=0.52 m、z=0.33 m）；0100 上到第一级（z=0.46 m）但没有继续。障碍路线保持通过：0200 终点 x=4.03 m，9.42 s 达成四足离地；训练末次最高档 crossings 台阶 216 次、障碍 500 次。

平地复放：0.4/0.6/1.2 m/s 指令实测 0.403/0.626/1.263；倒走 −0.3/−0.5/−0.75/−1.0 实测 −0.351/−0.599/−0.866/−1.052；1.6/2.0/2.4/2.8 实测 1.660/1.979/2.170/2.276，无摔倒。0.4 m/s 对角支撑 19.0/19.5%、摆动离地 22.9 mm；2.0 m/s 腾空 2.5%、离地 33.5 mm。三视角录像交独立视觉判读：0.4 m/s 是干净、对称、有屈腿抬脚的对角小跑，足印在髋/肩正下方、后足不外展；1.2 m/s 干净挺拔；2.0 m/s 每步有可见腾空相、落地稳定。高度仍未跟踪：0.18–0.31 m 指令实测 0.310–0.325 m。

结论：0.45 m/s 接近速度不足以解决 120 mm 台阶，台阶需要更直接的地形课程或奖励/地形参数改动；障碍路线在阶段 G 中保持通过。`policy-0200` 的平地步态干净、开发集 10/17，已作为零参数演示的最新权重。


## 结论与下一步

1. 阶段 A 越过“原地冻结”，阶段 B 把平地能力补齐：0.4–1.2 m/s 跟踪误差在 0.03 m/s 内，倒走 −0.89/−0.99，2.0 m/s 出现真实腾空相；坡面、起伏、碎块与两种摩擦地形都能跑完路线，`sprint-stop` 通过。
2. 开发集从阶段 A 的 1/17 提升到阶段 G 的 10/17。剩余缺口按影响排序：地形停步（5 项地形只差这一条）、120 mm 台阶路线、`height` 指令、`extreme` 极限指令；130 mm 障碍路线已在阶段 F/G 跑通，`push-forward` 在阶段 G 通过。
3. 最终检查点会退化：`policy-0800` 从 8/17 掉到 1/17，表现为走完后零指令停不住。后续训练固定“逐检查点评开发集、择优发布”，不默认取最后一点。
4. 阶段 C 把开发集推到 9/17、`stairs-down`/`sprint-stop` 通过、高度部分跟踪，但 0.4 m/s 退化成四拍爬行。阶段 D 只保留高度改动，0.4 m/s 仍退化，说明高度项本身与低速步态冲突。
5. 阶段 E 证明停步旋钮可以在不破坏低速步态的前提下使用，但无法把地形停步推到 0.98 的四足判据；失败形态是前足支撑、后足悬空的分载站姿（Insight #479），下一步需要停步动作本身的新训练项或更长的停步窗口。
6. 当前干净步态基线是阶段 G 的 `policy-0200`（10/17），已作为零参数演示的最新权重；阶段 B 的 `policy-0600` 保留为上一个标记版本。高度控制需要独立的解耦方案，不再在主策略上加大 `base_height`。
7. 阶段 F 把台阶与障碍各一半固定在最高档，障碍路线跑通、台阶仍停住；阶段 G 把训练台阶接近速度对齐开发集的 0.45 m/s，仍未解决 120 mm 台阶。地形停步已定位为前足支撑、后足悬空的分载站姿（Insight #479），按负责人决策等待 #477 高度课程合入后用 3.5–4.0 s 的更长停步窗口继续。

## 产物

- 阶段 A 权重与训练日志：[go2-463-stage-a](https://github.com/Mtrya/go2-stride/releases/tag/go2-463-stage-a)，`policy-1000.pt` SHA-256 `bb4a33a21981a8cdf181ca63f1c7f27d6bac42cc59d3f029fd80f08b8f5fef79`
- 开发集完整报告：同一 Release 的 `stage-a-dev.tar.gz`
- 原始数字：`stage-a-metrics.txt`
- 阶段 A 侧视录像：`stand.mp4`、`walk-0.4.mp4`、`walk-0.9.mp4`、`trot-1.2.mp4`
- 阶段 B 权重与训练日志：[go2-463-stage-b](https://github.com/Mtrya/go2-stride/releases/tag/go2-463-stage-b)，候选 `policy-0600.pt` SHA-256 `244d38050d93b8d24729c8efd689890ca52265b495bad8a0f6407e10b97ffd3a`
- 阶段 B 开发集报告与补充诊断：同一 Release 的 `stage-b-dev.tar.gz`、`stage-b-extra.tar.gz`
- 阶段 B 三视角录像：`front/side/rear-{0.4,1.2,2}.mp4`（0.4/1.2/2.0 m/s）
- 阶段 C 权重与报告：[go2-463-stage-c](https://github.com/Mtrya/go2-stride/releases/tag/go2-463-stage-c)，候选 `policy-0200.pt` SHA-256 `35d58f542af0500e02b57f2bf067790023c7d39fe7a936875c90f7323b44bfdb`
- 阶段 D 权重与报告：[go2-463-stage-d](https://github.com/Mtrya/go2-stride/releases/tag/go2-463-stage-d)，候选 `policy-0200.pt` SHA-256 `b7e0c9d8d38db6a84e2b604e438deee15b535e81c73c6c772ec2ce7cfffb2835`
- 阶段 E 权重与报告：[go2-463-stage-e](https://github.com/Mtrya/go2-stride/releases/tag/go2-463-stage-e)，候选 `policy-0200.pt` SHA-256 `0a00b0d6ad2618af10fd35eae29f00f0698c1d1c1d934bf9165059223018bac3`
- 阶段 F 权重与报告：[go2-463-stage-f](https://github.com/Mtrya/go2-stride/releases/tag/go2-463-stage-f)，`policy-0300.pt` SHA-256 `cc6133f3cf280771f88757df5a82402788a1459991f5cec77f2dd8159f51728f`（阶段 G 的初始权重）；0100/0200 检查点与三个检查点的开发集原始报告在同一 Release
- 阶段 G 权重与报告：[go2-463-stage-g](https://github.com/Mtrya/go2-stride/releases/tag/go2-463-stage-g)，候选 `policy-0200.pt` SHA-256 `1a84bd8437ffe2bc7ad6e22d9f93bb2cdcdcfb7f3760a9167fdedf7960a8d350`；同一 Release 有 `stage-g-policy.tar.gz`、`stage-g-dev-all.tar.gz`、训练日志、指标、三视角录像与 `go2-demo.json` 标记
