# Genesis 复杂地形课程训练

地形升降级与指令课程的原文对照见 [复杂地形课程与指令分布](../research/curriculum/terrain-and-command-curricula.md)。相同权重的双模拟器评估依据见 [奖励与迁移审查](../research/rewards-sim2sim/reward-and-transfer-review.md)。

[Issue #8](https://github.com/Mtrya/go2-stride/issues/8) 验证从已发布平地策略继续训练后，Go2 能否在坡面、台阶和障碍地面上完成路线并跟踪指令。第一轮核对训练课程的几何和升降级，比较平地初始化权重与课程检查点在开发地形的表现。课程成熟后再固定权重与评估条件，使用预留地形进行验收。

## 课程设置

平地保留三轴混合指令。坡面、台阶和障碍各占约四分之一的并行环境，起步时给出 0.5 m/s 持续前向指令。每个环境从最低难度开始，在边界内走到终点就升一级，摔倒、越出路线侧边界或 12 s 内未到达终点则降一级。场景几何与 MuJoCo 生成器共用。课程只使用开发尺寸以内的坡度、高度和独立训练种子。

| 地形 | 第一级 | 第二级 | 第三级 |
| --- | ---: | ---: | ---: |
| 坡面 | 2° | 4° | 8° |
| 台阶级高 | 12 mm | 25 mm | 45 mm |
| 障碍高度上限 | 12 mm | 30 mm | 55 mm |

Actor 使用原有 45 维本体和指令输入。Critic 额外读取机身线速度和沿机身偏航方向布置的 12 个采样点在地面上的相对高度。训练段基于正下方表面计算机身离地高度，平地保留原有的对角支撑奖励。初始化沿用平地 Actor 和动作分布，新增高度输入后的 Critic 独立初始化。难度按实际通过路线来调整，借鉴 Rudin 等人的地形课程。本轮只训练沿路线前进的跨越能力，平地负责保留变向和停步指令。 [Rudin 等，第 3.1 节](https://proceedings.mlr.press/v164/rudin22a.html)

## 本地验证

从 [平地 Release](https://github.com/Mtrya/go2-stride/releases/tag/flat-ground-walking) 解压 `flat-ground-walking.tar.gz`，保留 `retain-forward/policy-0200.pt` 的相对路径。CPU 冒烟使用四类地形各一个环境，采样 8 步并执行一次 PPO 更新。测试使用九组训练课程的 108 个点比对 Critic 高度查询与 MuJoCo 向下射线，高度差在 2 µm 公差以内。另在 Genesis 中验证到达终点时重置到更高一级、偏出路线后降级。

```bash
uv run --locked --extra genesis go2-genesis-train --device cpu --num-envs 4 --rollout-steps 8 --iterations 1 --config configs/rough-terrain-curriculum.toml --init-policy retain-forward/policy-0200.pt --output /tmp/go2-rough-smoke
uv run --locked --extra genesis pytest -q tests/test_genesis_terrain.py
```

## CPU 试训

使用 [8663bce](https://github.com/Mtrya/go2-stride/commit/8663bcee44ac6504946302c0770e7921e505bed9)、Genesis 1.5.0、PyTorch 2.15.0 和种子 1，运行 32 个环境、100 次更新，每次采样 24 步，共 76,800 条转移。训练结束时，8 个坡面环境均在第三级。第二级台阶和障碍各仅通过一次，说明两个课程确实进入了更高难度，但成功仍少。

```bash
uv run --locked --extra genesis go2-genesis-train --device cpu --seed 1 --num-envs 32 --rollout-steps 24 --iterations 100 --config configs/rough-terrain-curriculum.toml --init-policy retain-forward/policy-0200.pt --output /tmp/go2-rough-pilot
```

MuJoCo 比较同一套课程几何中的平地初始权重和第 100 次检查点。回放依次给 0.6 s 零指令、6.4 s 前向 0.5 m/s 和 1 s 零指令。下表给出机身达到的最远前向位置。终点分别为坡面 2.05 m、台阶 1.81 m、障碍 2.25 m。

| 课程地形 | 平地初始化 | CPU 第 100 次检查点 |
| --- | --- | --- |
| 2° 坡面 | 3.13 m，通过 | 4.33 m，通过 |
| 4° 坡面 | 2.91 m，通过 | 3.77 m，通过后摔倒 |
| 8° 坡面 | 2.23 m，通过 | 2.65 m，通过后摔倒 |
| 12 mm 台阶 | 1.21 m，未通过 | 3.36 m，通过 |
| 25 mm 台阶 | 0.95 m，未通过 | 1.61 m，摔倒 |
| 12 mm 障碍 | 3.32 m，通过 | 1.37 m，未通过 |
| 30 mm 障碍 | 0.63 m，未通过 | 1.51 m，未通过 |

12 mm 台阶是本轮可复跑的改善。第 100 次检查点在 5.00 s 走到终点，横向偏移 0.309 m，全程无摔倒。逐步足端轨迹显示两只前足约在 4.3 s 先踏上末段平台，右后足在 4.84 s 随后触地。在 25 mm 台阶上，机身于 6.62 s 越出侧边界，在 6.98 s 摔倒，说明路线内的横向稳定性也是此例的瓶颈。四类开发地形的默认常规序列仍未显示完整的越障跟踪能力。原 12.5 s 平地跟踪序列的前向 RMSE 从 0.149 升至 0.198 m/s，停步段前向速度中位数从 −0.004 升至 0.136 m/s。下一轮 GPU 训练同时关注更高课程的到达率和停步漂移，保留停步检查点对照。

[CPU 检查点、训练日志、开发地形回放与台阶录像](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-cpu-pilot)

下载并解压试训归档，在仓库根目录运行以下命令可复放 12 mm 台阶。我用发布归档重放时，400 条速度记录和 1,600 条足端记录与发布 CSV 完全一致。

```bash
run=/path/to/rough-terrain-cpu-pilot
info="$run/mujoco/scenes/stairs-0/terrain.json"
scratch=$(mktemp -d)
jq .parameters "$info" > "$scratch/course.json"
uv run --locked go2-mujoco-terrain stairs "$scratch/stairs" --seed "$(jq -r .seed "$info")" --parameters "$scratch/course.json"
MUJOCO_GL=egl uv run --locked go2-mujoco-eval "$run/training/policy-0100.pt" --terrain-dir "$scratch/stairs" --schedule "$run/mujoco/cross.json" --trajectory-out "$scratch/velocity.csv" --foot-trajectory-out "$scratch/feet.csv" --video-out "$scratch/stairs.mp4"
```

## 两组 Colab T4 训练

常速课程使用 [8663bce](https://github.com/Mtrya/go2-stride/commit/8663bcee44ac6504946302c0770e7921e505bed9)，种子 1、1,024 个环境、每轮 24 步，训练 200 次，共 4,915,200 条转移。Genesis 训练日志在最高一级台阶和障碍分别记录了 11 次和 20 次通过。MuJoCo 复放沿用 CPU 试训的固定序列和独立的开发场景。

| 检查点 | 开发 8° 坡面常规序列 | 12 mm 台阶 | 25 mm 台阶 | 45 mm 台阶 | 12 mm 障碍 | 平地停步前向中位数 |
| --- | --- | --- | --- | --- | --- | --- |
| 50 | 通过 | 通过 | 未到终点 | 未到终点 | 未到终点 | 0.145 m/s |
| 100 | 摔倒 | 通过 | 摔倒 | 摔倒 | 未到终点 | 0.377 m/s |
| 150 | 到终点后摔倒 | 通过 | 摔倒 | 到终点后摔倒 | 未到终点 | 0.481 m/s |
| 200 | 到终点后摔倒 | 通过 | 到终点后摔倒 | 到终点后摔倒 | 通过 | 0.513 m/s |

台阶和障碍列使用 0.5 m/s 固定前向序列。30 和 55 mm 障碍在第 200 次回放中都越出路线侧边界，尚未走完。同一权重在 25 和 45 mm 台阶上均登上平台，并分别在越过平台远端 0.60 s 和 0.28 s 后摔倒。仅把两个开发场景的平台向远端延长 3 m，两次回放就都走完全程，支持平台末端落差是此处的失稳诱因。

常速课程在续训期间逐渐失去平地停步。用同一平地初始权重、种子和训练规模做第二组对照，唯一的训练设置变化是在每段复杂地形的前进 2 s 后发出 1 s 零指令，再恢复前进。平地仍用原指令分布。两组使用 Genesis 1.5.0 和 PyTorch 2.15.0+cu132。

```bash
uv run --locked --extra genesis go2-genesis-train --device cuda --seed 1 --num-envs 1024 --rollout-steps 24 --iterations 200 --config configs/rough-terrain-curriculum.toml --init-policy retain-forward/policy-0200.pt --output /tmp/go2-rough-t4
uv run --locked --extra genesis go2-genesis-train --device cuda --seed 1 --num-envs 1024 --rollout-steps 24 --iterations 200 --config configs/rough-terrain-curriculum-with-pause.toml --init-policy retain-forward/policy-0200.pt --output /tmp/go2-rough-pause-t4
```

加入停步的课程使用 [cf5ad96](https://github.com/Mtrya/go2-stride/commit/cf5ad96375947d8cfe4ae6fb653f45270faf7b6d)，同样采集 4,915,200 条转移。12.5 s 平地跟踪序列的末段前向中位数从常速课程的 0.513 降到 0.448 m/s，仍高于停步判据。另用 0.6 s 零指令、2 s 前进、1 s 零指令、5 s 前进、1 s 零指令对比途中停步。两组第 200 次检查点在平地中途零指令后半段的实测前向中位数为 0.446 和 0.345 m/s。4° 坡面的对应值为 0.419 和 0.316 m/s。加入训练停步减少了前漂，两组仍难以停稳。

| 加入停步后的检查点及场景 | 机身首次到达终点 | 结果 |
| --- | ---: | --- |
| 150，25 mm 台阶，0.5 m/s 固定前进 | 4.48 s | 8 s 无摔倒 |
| 200，8° 坡面，开发常规序列 | 5.60 s | 10.04 s 无摔倒 |
| 200，30 mm 障碍，0.5 m/s 固定前进 | 3.94 s | 右后足未完全越过末块，8 s 无摔倒 |
| 200，30 mm 障碍，中途停步序列 | 4.40 s | 右后足未完全越过末块，9.60 s 无摔倒 |
| 200，45 mm 台阶，开发常规序列 | 5.28 s | 8.14 s 摔倒 |

25 mm 台阶和 8° 坡面的代表性通过分别在 4.40 s 和 5.44 s 已由四足轨迹核对。30 mm 障碍的末块后缘 x 坐标为 2.106 m。两条回放的机身均越线，但最后一帧的右后足球心 x 坐标分别为 1.952 m 和 1.949 m。逐步核对中，两条回放均未出现四个足端碰撞球同时完全越过末块的采样。

第 200 次检查点在更容易的 12 mm 台阶固定序列中停在途中，稳定通过的场景随检查点而变。下一轮的选择依据应同时考虑平地停步、完整清障和通过后的稳定性。预留地形留待同一候选权重完成开发地形验证后使用。

[T4 权重、两组回放、接触前数据与录像](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-t4-pilot)

解压 T4 归档后，用以下命令复放停步组第 200 次检查点在 30 mm 障碍上的机身越线与右后足滞留。使用障碍场景记录的种子 8589934602 和开发地形参数。

```bash
run=/path/to/rough-terrain-t4-pilot
info="$run/mujoco/scenes/obstacles-1/terrain.json"
scratch=$(mktemp -d)
jq .parameters "$info" > "$scratch/course.json"
uv run --locked go2-mujoco-terrain obstacles "$scratch/obstacles" --seed "$(jq -r .seed "$info")" --parameters "$scratch/course.json"
for schedule in cross pause-crossing; do
  uv run --locked go2-mujoco-eval "$run/training/pause/policy-0200.pt" \
    --terrain-dir "$scratch/obstacles" --schedule "$run/mujoco/$schedule.json" \
    --metrics-out "$scratch/$schedule-metrics.json" \
    --trajectory-out "$scratch/$schedule-velocity.csv" \
    --foot-trajectory-out "$scratch/$schedule-feet.csv"
done
```

使用 MuJoCo 4.1.0 和 PyTorch 2.15.0 在 Ubuntu CI 独立复跑了两段。两组分别跑完 400 和 480 个控制步，机身仍在 3.94 s 和 4.40 s 越线，均无摔倒。新增指标从碰撞几何得出末块后缘 2.10592048 m，两组的 `first_all_feet_clear_s` 均为 `null`。末帧右后足球心同原始轨迹在 1 mm 内一致。训练诊断可分别看机身进度与完整清障。 [T4 Insight #34](https://github.com/Mtrya/go2-stride/issues/34) · [回放 CI](https://github.com/Mtrya/go2-stride/actions/runs/47094838073)

## 增加停步和单轴指令的采样

[Issue #26](https://github.com/Mtrya/go2-stride/issues/26) 的这组对照检验指令采样能否恢复平地停步与单轴跟踪，同时保留开发地形的行走能力。用相同站姿独立复放 −0.25 m/s 的后退指令，平地初始化权重的前向中位数为 −0.024 m/s，常速组和停步组第 200 次检查点均前进，分别为 0.368 和 0.309 m/s。停步组第 200 次检查点在右移与右转单轴段也分别以 0.395 和 0.298 m/s 向前。正向指令在原复杂地形采样中占主导，优先检验增加其他指令的实际曝光。Unitree 的 Go2 公开训练配置为零指令保留单独的采样份额。 [Unitree Go2 训练配置](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py)

参照使用已发布的停步组。同样从平地权重开始，使用种子 1、1,024 个环境、每轮 24 步、200 次更新和同一奖励。新配方将平地环境份额从约四分之一提高到约二分之一。平地每次采样时，前后、横向和转向的单轴指令各占 18%，零指令占 23%，三轴组合占 23%。原先平地额外抽取固定前进指令的份额在这组取消。坡面、台阶和障碍仍用相同的 0.5 m/s 前向与途中停步序列。训练日志统计每轮真正施加的各类指令步数。

检查每 50 次更新的同一套开发回放。用此前固定的组合序列和六方向诊断，另外在常规范围内单独复核 −0.25 m/s 后退、±0.20 m/s 横移和 ±0.45 rad/s 原地转向。取运动段后半段的实测中位数，停步沿用平移速度范数 0.08 m/s 和转向速度绝对值 0.10 rad/s 的建议上限。平地两档直行的误差和四类开发地形轨迹用于检查行走是否退化。坡面、台阶和障碍同时查机身越线、摔倒与足端，首次到达终点后继续回放至固定序列结束。预留地形留待候选权重通过开发验证。

```bash
uv run --locked --extra genesis go2-genesis-train --device cuda --seed 1 --num-envs 1024 --rollout-steps 24 --iterations 200 --config configs/rough-terrain-balanced-commands.toml --init-policy retain-forward/policy-0200.pt --output /tmp/go2-rough-balanced
```

训练使用 [356a638](https://github.com/Mtrya/go2-stride/commit/356a6386faafe915777c2302d848f26d8c2efab3)、Colab T4、Genesis 1.5.0 和 PyTorch 2.15.0+cu132，收集 4,915,200 条转移。实际采样中，单轴前进占 48.6%，单轴后退占 3.0%，零指令占 19.1%，两向横移合计占 9.2%，两向转向合计占 8.8%，组合指令占 11.3%。这些类别按采样步计，包含复杂地形在内的全部环境。平地采样调整后，复杂地形的固定前进和不对称的前后速度范围仍使单轴前进远多于后退。

| 更新次序 | 后退指令 −0.25 m/s 时的实测前向速度，停步组 → 平衡采样 | 平地末段停步速度范数，停步组 → 平衡采样 | 平衡采样末段偏航速度绝对值 |
| --- | ---: | ---: | ---: |
| 50 | 0.013 → 0.004 m/s | 0.166 → 0.119 m/s | 0.122 rad/s |
| 100 | 0.177 → 0.204 m/s | 0.378 → 摔倒后无样本 | 无样本 |
| 150 | 0.303 → 0.222 m/s | 0.404 → 0.369 m/s | 0.106 rad/s |
| 200 | 0.309 → 0.208 m/s | 0.457 → 0.379 m/s | 0.062 rad/s |

速度统计取控制段后半程的样本中位数。第 50 次检查点在两档单轴直行的实测中位数为 0.453 和 0.624 m/s，接近 0.45 和 0.65 m/s 的指令。当指令为 ±0.20 m/s 横移时，实测横向为 +0.130 和 −0.055 m/s，同时向前 +0.198 和 +0.060 m/s。第 200 次检查点的横向响应降为 +0.041 和 −0.027 m/s，前漂升至 +0.435 和 +0.270 m/s。实测转向为 +0.357 和 −0.471 rad/s，两段仍同时前进。这个配方减轻了部分前漂，未恢复持续后退、左右横移和停步。

第 150 次检查点在本轮同时跑完 8° 坡面的常规序列，并在 30 mm 障碍通过四足清障。固定前进序列下，45 mm 台阶四足越过末级踏面后在平台末段摔倒，25 mm 台阶全程无摔倒却停在途中。55 mm 障碍于 2.86 s 摔倒。第 200 次检查点在 30 mm 障碍上三项结果也分开出现，四足于 3.88 s 越过末块，全程站立，机身轨迹偏出路线且未满足终点条件。

| 第 150 次检查点的开发回放 | 前向 RMSE（m/s） | 横向 RMSE（m/s） | 偏航 RMSE（rad/s） | 机身越线 | 四足清障 | 摔倒 |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 平地，组合序列 | 0.287 | 0.152 | 0.181 | 是 | — | 否 |
| 8° 坡面，常规序列 | 0.193 | 0.107 | 0.149 | 是 | — | 否 |
| 12 mm 台阶 | 0.223 | 0.107 | 0.171 | 是 | 3.80 s | 否 |
| 25 mm 台阶 | 0.298 | 0.105 | 0.245 | 否 | 无 | 否 |
| 45 mm 台阶 | 0.310 | 0.105 | 0.293 | 是 | 4.86 s | 是 |
| 12 mm 障碍 | 0.222 | 0.091 | 0.154 | 是 | 3.88 s | 否 |
| 30 mm 障碍 | 0.303 | 0.106 | 0.222 | 是 | 6.32 s | 否 |
| 55 mm 障碍 | 0.149 | 0.336 | 0.434 | 否 | 无 | 是 |

表中台阶和障碍均用同一 8 s 前进序列。权重、训练日志、开发地形参数、实际指令、汇总指标、逐步速度和足端轨迹均存入归档。两组各一次训练，平地比例与指令分布一并改变。结果支持在这组配方下观察到的权衡，无法分辨两项设置各自的作用。当前四个检查点均未通过开发验收，预留地形未用于比较。 [平衡采样试验归档](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-balanced-commands)

## 单独增加后退指令曝光

在 [#48](https://github.com/Mtrya/go2-stride/issues/48) 中，用相同初始权重和训练源码延用平衡配方。在平地采样中用 −0.25 m/s 后退替换 30% 的原抽样，保持复杂地形的指令和奖励。与平衡组前 100 次更新相比，两组各收集 2,457,600 条转移。后退步数由 69,716 增至 414,721（2.8% 至 16.9%），单轴前进占比由 49.2% 降至 47.6%，零指令占比由 18.6% 降至 14.6%。

```bash
uv run --locked --extra genesis go2-genesis-train --device cuda --seed 1 --num-envs 1024 --rollout-steps 24 --iterations 100 --config configs/rough-terrain-backward-anchor.toml --init-policy retain-forward/policy-0200.pt --output /tmp/go2-rough-backward
```

| 第 100 次检查点的平地后退指令 | 平衡组实测前向中位数 | 增加后退曝光组实测前向中位数 |
| --- | ---: | ---: |
| −0.15 m/s | +0.252 m/s | +0.050 m/s |
| −0.25 m/s | +0.204 m/s | −0.011 m/s |
| −0.30 m/s | +0.188 m/s | −0.021 m/s |

固定后退曝光压低了前漂。到第 100 次更新，相邻两档后退仍有明显误差，左移时仍向前 0.292 m/s。平地组合序列完整跑完，末段速度范数为 0.123 m/s，偏航速度绝对值为 0.075 rad/s。参考平衡组在相同指令序列末段之前摔倒。开发地形中，12 mm 台阶的四足清障时间为 3.72 s，全程无摔倒。常规 8° 坡面到达终点后摔倒，25 mm 台阶途中摔倒，45 mm 台阶和 30 mm 障碍均未完成。两组各用一个种子。这组短跑能表明前漂对采样的响应，尚无可用的后退步态。 [权重、训练步数和同更新数回放](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-balanced-commands)

### 接触前对照

用常速课程的第 50 次检查点，从同一站姿输入同一序列，只替换平地前方的几何。第一处台阶接触在 1.302 s，第一处障碍接触在 1.006 s，均由左前足触发。接触前分别有 65 和 50 个控制步，各自与平地回放的机身速度、机身位置和四足球心轨迹逐样本相同。这为接触前轨迹比较建立了本体策略对照。HIM 以本体历史估计环境扰动所产生的机器人响应，前视探索可在出现这类响应前比较足端变化。 [HIM，第 3 节](https://arxiv.org/html/2312.11460v3) · [探索 Issue #10](https://github.com/Mtrya/go2-stride/issues/10)

## 台阶和障碍对持续前向速度的响应

[#82](https://github.com/Mtrya/go2-stride/issues/82) 在同一个平衡采样第 150 次检查点上分离持续前向速度和起步的影响。阶段复跑发现，25 mm 台阶在常规序列下通过，在固定 0.50 m/s 序列下停在末段；30 mm 障碍的结果相反。常规序列的障碍侧界穿越发生在 0.34 m/s 直行段。参考 Margolis 等按指令组合报告跟踪误差的做法，这里分别报告每个地形和速度条件。 [Margolis 等，第 III-E 节](https://arxiv.org/html/2205.02824#S3.SS5)

使用 [2eb3382](https://github.com/Mtrya/go2-stride/commit/2eb3382427dd3d120e75513ae38c7c2a5d118c9c) 的 MuJoCo 4.1.0 入口。源权重是平衡采样归档的 `training/policy-0150.pt`，SHA-256 为 `905fb30e3d54d19b11977a431b18b70c7faaba803840145823c389e29e477f21`。复用 25 mm 台阶（种子 8589934599）和高度上限 30 mm 障碍（种子 8589934602）的开发几何。两档先共享 0.6 s 静止与 0.8 s 的 0.18 m/s 起步，再保持 0.34 或 0.50 m/s 共 8 s，最后给 1 s 零指令。直接起步组去掉 0.8 s 的中间段，并保留静止、持续直行及停步时长。全程横移、转向指令均为零。 [原始权重](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-balanced-commands) · [指令、逐步轨迹、复跑脚本和录像](https://github.com/Mtrya/go2-stride/releases/tag/terrain-command-speed-replay)

| 开发场景 | 起步 | 指令 m/s | 首次接触 s | 四足清障 s | 机身首次到终点 X s | 首次出侧界 s | 通过 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 25 mm 台阶 | 低速过渡 | 0.34 | 1.066 | 4.94 | 5.02 | — | 是 |
| 25 mm 台阶 | 低速过渡 | 0.50 | 1.066 | — | — | — | 否 |
| 25 mm 台阶 | 直接 | 0.34 | 1.066 | 4.60 | 4.66 | — | 是 |
| 25 mm 台阶 | 直接 | 0.50 | 1.064 | — | — | 9.38 | 否 |
| 30 mm 障碍 | 低速过渡 | 0.34 | 0.772 | — | — | 7.56 | 否 |
| 30 mm 障碍 | 低速过渡 | 0.50 | 0.772 | 6.26 | 6.22 | 6.50 | 是 |
| 30 mm 障碍 | 直接 | 0.34 | 0.770 | 7.36 | 7.16 | 4.12 | 否 |
| 30 mm 障碍 | 直接 | 0.50 | 0.772 | 6.32 | 6.22 | 8.66 | 是 |

八次均跑满，无摔倒。通过沿用路线判据，要求机身在侧界内到达终点，四足全部越过末段，而且全程存活。低速过渡两档在前 1.4 s 的机身速度和四足轨迹逐样本一致，且均由左前足率先触地形。速度切换发生在首次接触地形之后，两档从同一物理状态接到不同指令。0.50 m/s 的两条台阶回放，机身最远均约 1.75 m，离终点 1.81 m 还有约 6 cm。0.34 m/s 的直接起步障碍回放在 x = 0.94 m 就出界，之后四足越过末块的 X 坐标。0.50 m/s 的两条障碍回放均在清障后出界，其中低速过渡组在 6.50 s 出界时仍处于直行段，直接组则在零指令段。八次回放在最后 0.5 s 的实测前向速度中位数为 0.263–0.649 m/s。

在这个权重和这两条开发路线中，两种起步均复现了按速度反转的通关结果。起步影响 0.34 m/s 障碍的出界方向、清障记录和 0.50 m/s 下清障后的侧漂出现时间。对 #26，单次前向清障应同时保留侧界、清障后行进和停步证据，才能选出适合切换指令的候选权重。对 #27，这两档是已复现的开发诊断条件，仍需在最终权重上固定全部验收指标。 [主训练 #26](https://github.com/Mtrya/go2-stride/issues/26) · [独立验收 #27](https://github.com/Mtrya/go2-stride/issues/27)
