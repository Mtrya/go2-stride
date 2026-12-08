# 前视联合训练的失败诊断与分阶段配方

[#409](https://github.com/Mtrya/go2-stride/issues/409) 的冻结配方要求从零训练 1,500 次更新（128 环境 × 24 步，共 4,608,000 条转移），一次得到覆盖全速段、蹲起、高台阶与真崎岖的单一前视权重。[#446](https://github.com/Mtrya/go2-stride/issues/446) 记录这次训练的结果、排除项与替代配方。结论是：该配方在从零训练下没有学会指令跟踪与台阶/障碍通过；把同样的策略与控制在温和课程上先训练，可以稳定学会行走、零指令静止与 12 mm 台阶通过，但 70 mm 台阶仍需要更长的课程。

## 冻结配方的训练结果

源码 `182b926`、配方 [configs/rough-terrain-perceptive-development.toml](../../configs/rough-terrain-perceptive-development.toml)（当时位于该提交，后续在主线改名）、Colab T4、种子 1，1,500 次更新。训练覆盖由 `checkpoint_every` 逐行核验：4,608,000 条转移、21 条课程、三种高程噪声模式，地形变指令自第 509 次更新起出现。

开发集 17 项计分用例（`--split dev --no-video`）：

| 更新 | 通过 | 备注 |
| ---: | ---: | --- |
| 0100 | 1/17 | 仅站立；台阶 0.32 s 跌倒 |
| 0300 | 1/17 | 仅站立；完全冻结（所有指令下 0.0003 m/s） |
| 0600 | 0/17 | 零指令 0.341 m/s、四足同时着地 8% |
| 1000 | 0/17 | 零指令 0.347 m/s、四足着地 0% |
| 1500 | 0/17 | 零指令 0.581 m/s、四足着地 0%；坡面 6.60 s 跌倒 |

训练日志里的地形课程解释了失败点：坡面 13 个环境全部升到第 3 档（707 次 crossing），连续起伏 124 次、碎块 118 次；**台阶与障碍全部停在入门档，整个训练 0 次 crossing**（台阶 648 次失败、障碍 629 次失败）。开发集上台阶与障碍的失败码为 `terrain-stop/stop_outside_terrain` 与 `all_feet_clearance`。

对 `policy-1500.pt` 的平地直测（原生 MuJoCo，每条指令 200 步、取末 50 步均值）：

| 检查点 | 0 | 0.35 | 0.5 | 1.0 | 2.0 | 横移 0.3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 公开前视 Demo（历史配方） | 0.0006 | 0.43 | 0.58 | 1.07 | 1.65 | 0.33 |
| 联合 0300 | 0.0002 | 0.0002 | 0.0003 | 0.0003 | 0.0003 | 0.0000 |
| 联合 0600 | 0.33 | 0.32 | 0.33 | 0.34 | 0.41 | 0.14 |
| 联合 1500 | 0.64 | 0.80 | 0.86 | 0.93 | 0.89 | 0.00 |

网络层面对指令是有响应的（固定其余输入、把 vx 从 0 改到 2.0，动作最大差 0.65），所以问题不是观测断线，而是闭环落进了固定步态吸引子。130 秒开发集台阶回放的轨迹显示：机器人 1.3 s 走到立面（前足趾尖 x≈0.661 m，立面在 0.65 m），随后 10 秒零抬脚冻结，无足外接触、无判倒。训练侧同样没有成功样本可供学习。

## 排除项

同源码、种子 1 的单变量对照（每组 1–2 次运行）：

| 对照 | 预算 | 结果 |
| --- | ---: | --- |
| 逐里程碑冻结配方 | 128×1500 | 指令盲、台阶/障碍 0 crossing |
| 去掉 `hip_pos` | 128×800 | 全部地形 0 crossing（比原配方更差） |
| 去掉地形变指令 | 1024×300 | 坡面 0 crossing（同期原配方 57） |
| 去掉高程噪声 | 1024×300 | 坡面 229、起伏 94、碎块 71；零指令 −0.003 m/s、行走速度饱和 0.55 m/s |
| 去掉高程噪声 | 1024×800 | 到 613 次时坡面 762、起伏 313、碎块 235；台阶/障碍仍 0 |
| 历史可用配方改 512 环境 | 512×150 | 学不会站立（机身 0.09 m） |
| 联合配方 1024 环境 | 1024×300 | 全指令冻结（vx ≤0.009 m/s） |

**这些单种子对照不能当作因果结论**：同一配置、同一种子跑两遍，第 1 次更新逐位相同，第 2 次出现 1e-6 级差异后轨迹完全分叉（一遍 229 次坡面 crossing，另一遍 266 次时仍为 0）。Genesis + GPU 的浮点非确定性会被 RL 放大，后续对照至少需要 2–3 个种子。

历史 `encoded-probe-training-80mm.md` 的从零成功记录给了另一条线索：同一台 T4、1024 环境 × 300 次，但指令只到 0.75 m/s、地形从 12 mm 起、无高程噪声/变指令/`hip_pos`。联合配方第一次更新就要求全速段与 70 mm 台阶，属于难度跨度过大。

## 分阶段配方

保留联合配方的 160 点 CNN `[policy]` 与 `[control]`，只改训练难度，使两个阶段之间可以直接 `--init-policy` 切换（`tools/check_init_policy.py` 报 `compatible: true`）。

**阶段一** [configs/stage1-gentle-terrain.toml](../../configs/stage1-gentle-terrain.toml)：`rough-development` 地形但台阶 12/25/45/80 mm、障碍 12/30/55/80 mm、连续起伏 12/25/45/80 mm，指令 −0.35–0.75 m/s、锚定 0.5 m/s 占 33%，无高程噪声、无地形变指令、无 `hip_pos`，1024 环境 × 300 次。

| 种子 | reward | vx 跟踪 RMSE | 坡面 | 台阶 | 障碍 | 连续起伏 | 碎块 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.954 | 0.303 | 475 | 244 | 194 | 386 | 316 |
| 2 | 1.939 | 0.304 | 102 | 57 | 61 | 89 | 86 |

两个种子都学会零指令真静止（种子 1 直测 −0.0009 m/s；0.35/0.5 指令实测 0.44/0.47 m/s）。课程在 300 次内只推进到台阶 25 mm：种子 1 的 88 个台阶环境升到第 2 档，25 mm 尚无通过。

**阶段二** [configs/stage2-joint-continuation.toml](../../configs/stage2-joint-continuation.toml)：从阶段一种子 1 用联合配方续训 400 次（1024 环境，9.83M 转移；全速段、台阶 70/95/120 mm、高程噪声 100 次升满、地形变指令 0.15、`hip_pos = 0.30`）。训练 crossing：坡面 2,602、连续起伏 1,166、碎块 611、台阶 0、障碍 1；vx 跟踪 RMSE 0.460。开发集 1/17，仅 `stand` 通过；`stop-after-lateral` 只差 `lateral/vy_rmse`，`stop-after-yaw` 只差 `yaw/vx_rmse`；坡面与障碍判倒、台阶未清障。

阶段二恢复了坡面/起伏/碎块的通过并保住了站立与大部分指令跟踪，但 70 mm 台阶没有从阶段一迁移过来——阶段一的课程只到 25 mm。把阶段一延长到 900 次（累计 580 次时：台阶 12 mm 617 次、25 mm 55 次、vx 跟踪 0.222）仍在 45 mm 之前，说明台阶难度需要按课程逐级推进，不能跳档。

**5 级细阶梯**（[configs/stage1-gentle-terrain.toml](../../configs/stage1-gentle-terrain.toml) 的台阶/障碍/起伏改为 12/25/40/55/70 mm、坡面五档，其余不变）：1,200 次训练（600 + 600 续训）后 vx 跟踪 0.214，台阶 12 mm 170、25 mm 1,079、**40 mm 0**；障碍 40 mm 322、55 mm 4；坡面/起伏/碎块均到最高档。40 mm 连续台阶在 1,200 次内仍未通过，而 40 mm 离散障碍可以，差别在连续多级台阶的落脚。

**从 5 级阶梯续训联合特征**（保留阶梯地形，叠加全速段、噪声 100 次升满、地形变指令 0.15、`hip_pos`，各 400 次）：

| 续训 | 训练 crossing（台阶 12/25/40） | vx 跟踪 | 开发集 |
| --- | --- | ---: | ---: |
| 第一段 | 124 / 588 / 5 | 0.400 | **3/17**（站立组 3/3） |
| 第二段 | 102 / 571 / 60 | 0.337 | 2/17（`stand`、`stop-after-yaw`） |

第一段是当前最好成绩：`stand`、`stop-after-lateral`、`stop-after-yaw` 全部通过；其余用例主要差在速度跟踪与地形停步细节（`push-left` 只差 `recover/vx_rmse`），坡面判倒、70 mm 台阶未清障。第二段把台阶 40 mm 的训练通过从 5 次提高到 60 次，但开发集没有稳定收益。

## 复跑

```bash
uv run --locked --extra genesis go2-genesis-train --device cuda \
  --config configs/stage1-gentle-terrain.toml --seed 1 --output runs/stage1
uv run --locked --extra genesis go2-genesis-train --device cuda \
  --config configs/stage2-joint-continuation.toml \
  --init-policy runs/stage1/policy-0300.pt --seed 1 --output runs/stage2
uv run --locked python tools/eval_acceptance.py runs/stage2/policy-0400.pt runs/stage2-dev \
  --split dev --no-video
```

阶段一权重、日志与阶段二的 19 份开发集报告已发布：[阶段一](https://github.com/Mtrya/go2-stride/releases/tag/go2-446-stage1-gentle)、[阶段二](https://github.com/Mtrya/go2-stride/releases/tag/go2-446-stage2-joint)、[5 级阶梯](https://github.com/Mtrya/go2-stride/releases/tag/go2-446-stage1-ladder5)、[阶梯续训](https://github.com/Mtrya/go2-stride/releases/tag/go2-446-stage1-ladder5b)、[联合特征第一段](https://github.com/Mtrya/go2-stride/releases/tag/go2-446-stage2b)、[第二段](https://github.com/Mtrya/go2-stride/releases/tag/go2-446-stage2c)。

## 待解决

- 40 mm 以上连续台阶仍未通过：1,200 次阶梯课程只到 25 mm，联合续训后 40 mm 训练通过 60 次但开发集 70 mm 未清障。需要更长的阶梯课程或专门的台阶课程（例如更窄的档位间距、后足净空项）。
- 全速段（1.5–2.0 m/s 奔跑）与横移仍未学会；开发集的 `walk-and-trot`、`six-directions`、`running-stop`、`height` 均因此失分。2.0 m/s 的锚定样本只占 10%，可能需要单独的高速阶段。
- 地形停步（`terrain-stop` 的四足着地、抬脚、关节速度、滑移）在坡面与起伏上仍不达标，是 `ramp`、`rough`、`rubble` 失分的主因之一。
- 单种子对照不可靠，下一轮对照与最终训练需要至少两个种子。
- 正式验收（预留集、遮蔽对照、Demo 实装）仍以 #409 为准；本轮最好成绩是 3/17，没有可冻结的交付权重。
