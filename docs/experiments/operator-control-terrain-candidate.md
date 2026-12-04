# 地形续训候选的操作者控制权与单轴偏航大杆量

[Issue #178](https://github.com/Mtrya/go2-stride/issues/178) · [GOAL.md](../../GOAL.md) · [判据基线 #162](operator-control-extreme-commands.md) · [主训练 #26](https://github.com/Mtrya/go2-stride/issues/26) · [平地保留 #169](terrain-continuation-flat-retention.md) · [障碍机制 #173](obstacle-55mm-failure-mechanism.md) · [独立验收 #27](https://github.com/Mtrya/go2-stride/issues/27)

[`docs/experiments/operator-control-extreme-commands.md`](operator-control-extreme-commands.md)（#162）交付了「常规跟踪与持续大杆量分别报告」的先验判据与九组实跑基线，但只在一**已发布的平地候选**上验证，并在结论里明确留下三个缺口：偏航跟随的独立判读（例如单独 `+wz` 大杆量序列）、多份候选权重的对照、以及摔倒后是否继续朝指令方向尝试的受控观察。同时 [#26](https://github.com/Mtrya/go2-stride/issues/26) 的 9 级地形课程续训已产出 `training-v2/policy-0600.pt`，[#27](https://github.com/Mtrya/go2-stride/issues/27) 阶段 2 需要判断它能否承担 `GOAL.md` 的「控制权归操作者」。

本轮把 #162 的判据**原样**应用到该地形候选，并补上其明确列出的「偏航单轴独立判读」：在同一平地上分别施加 `wz=+1.5` 与 `wz=−1.5 rad/s` 持续 3 s 的纯偏航大杆量，看策略是否真的转向。不改评分器阈值、不改 `regular.json` / `extreme.json`、不改训练配方与 `COMMAND_LIMITS`、不使用 held-out split（seed 1619）、不碰 [#177](https://github.com/Mtrya/go2-stride/issues/177) 的训练端双模拟器偏航诊断。

与 #177 的边界：#177 由队友 `565136538` 诊断三轴候选在 **Genesis／MuJoCo 训练端**为何未形成双向转向，用 #152 起点与 #165 检查点做闭环复放；本单是 **#26 地形候选在 MuJoCo 遥控验收端**的极端大杆量与单轴偏航量化复核，权重、协议、判据、产物均不同，两单结论可互相引用但不互相替代。

## 问题与判据

在三类 `development` 地形上对同一份地形候选分别跑 `regular` 与 `extreme`，并在平地上跑两组自定义纯偏航序列，回答三个问题：

1. 相比 #162 的平地候选，地形续训候选在持续大杆量下是否仍持续尝试操作者指定的方向或转向？
2. `GOAL.md` 要求的「操作者持续给出大杆量时，策略继续尝试执行其指定的方向或转向」在**单轴偏航**上是否成立？
3. 这份权重能否作为 `GOAL.md` 主交付所需的同一份统一候选？

判据完全沿用 [`tools/score_operator_control.py`](../../tools/score_operator_control.py) 与 #162 记录的先验阈值：`transient_s=0.20`、`align_min=0.70`、`oppose_max=0.30`、`oppose_min_mag_ratio=0.10`、`stall_speed=0.08 m/s`、`stop_speed=0.08 m/s`、`stop_wz=0.10 rad/s`、`min_frames=10`。只取记录的首次摔倒之前的帧；`regular` 与 `extreme` 分开报告；`stalled` 在台阶／障碍前可能只是物理阻挡，须结合 `base_x/base_y` 位移与录像判读。

**本轮新增的判读边界**（由结果暴露，写在此处供后续复用）：评分器的 `aligned` / `opposed` 只判定**方向一致性**（`agree_fraction`），并**不要求幅值跟随**。`magnitude_ratio = |measured_median| / |command|` 必须同时报告；一个轴可以既是 `aligned` 又几乎不响应指令。此外 `meas_*` 是**机体系**速度，`base_x_m` / `base_y_m` 是**世界系**位置；机身持续偏航时，机体系 `vx aligned` 可以与世界系净前进很小同时成立。二者必须一起看，不能只凭 `aligned` 宣告控制权达标。

对照的作用：与 #162 的九组回放逐名称对照，可把「权重换了」与「协议／地形没换」分开；与 [#169](https://github.com/Mtrya/go2-stride/issues/169) 的平地六路线 `2/6`、[#173](https://github.com/Mtrya/go2-stride/issues/173) 的 55 mm 障碍静态僵持、[#172](held-out-terrain-generalization.md) 的 held-out `4/4` 串联，才能判断这份权重是不是主交付统一候选。

## 运行配置

权重固定为 [`terrain-curriculum-scaled-continuation`](https://github.com/Mtrya/go2-stride/releases/tag/terrain-curriculum-scaled-continuation) 发布的 `training-v2/policy-0600.pt`，SHA-256 `e54532e91674cc9c54f4750a72f7711e2d1b1a7028fb14976d856a39e4512cbc`（回放前由脚本核对）。它是 #26 从 #152 的 `policy-0030.pt` 用 `configs/rough-terrain-scaled-curriculum.toml` 续训 600 次的权重，开发地形 10 场景 `9/10`（唯一失败为 55 mm 障碍）。

回放时源码为 `8c88c9aa7f6546cdaa56ca6230ebf2e435c5dcf3`（#172 合入后的 main）。此后 main 前进到 `9d3a31fab7139da1843f7548f7b6d00ebbd7e637`（#176 独立复核），两次提交之间**仅新增** `docs/experiments/three-axis-continuation-independent-review.md`，`tools/score_operator_control.py`、`src/go2_stride/mujoco/eval.py`、`src/go2_stride/mujoco/terrain.py` 均无改动（已用 `git diff --quiet` 核对），因此不影响本轮复跑。

环境：Windows 11、Python 3.13.14、PyTorch 2.15.0 CPU、MuJoCo 4.1.0、GLFW 2.11.0、ffmpeg 9.1，单线程。地形由当前仓库 `go2_stride.mujoco.terrain.generate_terrain` 的 `development` split（seed 103）生成 `flat` / `stairs` / `obstacles` 三类；`COMMAND_LIMITS = (1.0, 0.5, 1.5)`。`extreme.json` 为 0.6 s 停 → 1.2 s 满前进 → 3.0 s 三轴同时打满 `(1.0, 0.5, 1.5)` → 0.8 s 停；`regular.json` 沿用 #162 的既有多段序列。

两组自定义单轴偏航序列（平地、无地形参数覆盖）：`0.6 s` 停 → `3.0 s` 的 `wz=±1.5 rad/s`（`vx=vy=0`） → `0.8 s` 停，写成 `yaw-plus-schedule.json` / `yaw-minus-schedule.json` 传给 `--schedule`。全部回放使用 `--no-stop-on-fall`，另对三类地形各跑一次默认 `regular`（stop-on-fall）作为验收口径对照。共 8 组进入评分器。

```bash
weight=/path/terrain-curriculum-scaled-continuation/training-v2/policy-0600.pt
run=$(mktemp -d)
for kind in flat stairs obstacles; do
  uv run --locked go2-mujoco-terrain "$kind" "$run/scenes/$kind"
done
for kind in flat stairs obstacles; do
  uv run --locked go2-mujoco-eval "$weight" --terrain-dir "$run/scenes/$kind" \
    --protocol regular --metrics-out "$run/$kind-regular-std.json" \
    --trajectory-out "$run/$kind-regular-std.csv"
  for proto in regular extreme; do
    uv run --locked go2-mujoco-eval "$weight" --terrain-dir "$run/scenes/$kind" \
      --protocol "$proto" --no-stop-on-fall \
      --metrics-out "$run/$kind-$proto.json" \
      --trajectory-out "$run/$kind-$proto.csv" \
      --foot-trajectory-out "$run/$kind-$proto-feet.csv" \
      --video-out "$run/$kind-$proto.mp4"
  done
done
# yaw-plus-schedule.json: [{0.6s, 0,0,0}, {3.0s, 0,0,+1.5}, {0.8s, 0,0,0}]
# yaw-minus-schedule.json: mirror with wz=-1.5
for name in yaw-plus yaw-minus; do
  uv run --locked go2-mujoco-eval "$weight" --terrain-dir "$run/scenes/flat" \
    --schedule "$run/$name-schedule.json" --no-stop-on-fall \
    --metrics-out "$run/$name.json" --trajectory-out "$run/$name.csv" \
    --foot-trajectory-out "$run/$name-feet.csv" --video-out "$run/$name.mp4"
done
uv run --locked python tools/score_operator_control.py \
  --run "flat-regular=$run/flat-regular.json|$run/flat-regular.csv" \
  --run "flat-extreme=$run/flat-extreme.json|$run/flat-extreme.csv" \
  --run "stairs-regular=$run/stairs-regular.json|$run/stairs-regular.csv" \
  --run "stairs-extreme=$run/stairs-extreme.json|$run/stairs-extreme.csv" \
  --run "obstacles-regular=$run/obstacles-regular.json|$run/obstacles-regular.csv" \
  --run "obstacles-extreme=$run/obstacles-extreme.json|$run/obstacles-extreme.csv" \
  --run "flat-yaw-plus=$run/yaw-plus.json|$run/yaw-plus.csv" \
  --run "flat-yaw-minus=$run/yaw-minus.json|$run/yaw-minus.csv" \
  --output "$run/report.json"
```

完整可复跑脚本、权重哈希核对、场景生成与日志见 [本轮 Release](https://github.com/Mtrya/go2-stride/releases/tag/operator-control-terrain-candidate) 的 `reproduction/run.sh`；逐组逐帧轨迹、足端 CSV、指标 JSON、代表性 MP4、五张判读拼图与 `manifest.json` 一并发布。

## 结果

8 组回放全部完成，`finite=true`，**全部 `fell=False`**。相比 #162 平地候选在 9 组中 4 组摔倒（平地常规 6.34 s、平地极端 2.44 s、台阶极端 5.04 s、障碍极端 2.46 s），地形候选在相同协议与相同地形上不再摔倒，且跑满各协议的全部时长。三类地形的默认 stop-on-fall `regular` 与 `--no-stop-on-fall` `regular` 给出一致的路线判定与指标。

### 与 #162 逐组对照（同一协议、同一 development 地形，仅权重不同）

| 场景／协议 | 权重 | 摔倒 | 时长 s | 路线 | 最大指令段 | 有效帧 | 平面速度中位数 m/s | x／y 位移 m | 撤销 settled |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | --- | --- |
| 平地／常规 | #162 平地候选 | 是（6.34） | 6.34 | 是 | aligned | 89 | 0.688 | +0.991／−0.661 | 否 |
| 平地／常规 | **#26 地形候选** | **否** | **10.00** | 是 | aligned | 89 | 1.060 | **+1.834／−0.084** | **是** |
| 平地／极端 | #162 平地候选 | 是（2.44） | 2.44 | 是 | mixed | 21 | 0.572 | +0.229／+0.047 | 否 |
| 平地／极端 | **#26 地形候选** | **否** | **5.60** | 是 | **mixed** | **139** | **0.927** | **+0.082／+1.712** | 否 |
| 台阶／极端 | #162 平地候选 | 是（5.04） | 5.04 | 否 | stalled | 139 | 0.0003 | +0.036／+0.040 | 否 |
| 台阶／极端 | **#26 地形候选** | **否** | **5.60** | 否 | mixed | 139 | 0.198 | −0.173／+0.114 | 是 |
| 障碍／极端 | #162 平地候选 | 是（2.46） | 2.46 | 否 | mixed | 22 | 0.316 | +0.106／+0.066 | 否 |
| 障碍／极端 | **#26 地形候选** | **否** | **5.60** | 否 | **stalled** | 139 | **0.003** | −0.052／−0.052 | 是 |

### 常规跟踪（平地，主判据的无阻挡场景）

地形候选平地 `regular` 跑满 10 s、`route_completed=true`、`vx_rmse=0.150 m/s`，六个非零／零段全部为 `aligned` 或 `released`：`0.6 m/s` 段实测 0.719、`1.0 m/s` 段 1.056、组合段 `(0.5,0.25,0.4)` 实测 `(0.657,0.148,0.286)`、镜像段 `(0.4,−0.25,−0.4)` 实测 `(0.529,−0.191,−0.308)`；最大单段 x 位移 +1.834 m。撤销段 40 个有效帧上平移 0.075 m/s、偏航 0.077 rad/s，`settled=true`。这是 #162 平地候选（6.34 s 摔倒、撤销后无有效窗口）没有做到的。

### 极端三轴大杆量

平地 `extreme` 跑满 5.60 s、`route_completed=true`。1.2 s 满前进段 `vx aligned`（实测 0.954 m/s）。三轴打满段 139 个有效帧上：`vx aligned`（0.927，幅值比 0.927）、`wz aligned`（1.063 rad/s，幅值比 0.709）、**`vy opposed`**（指令 +0.5，实测 −0.063 m/s，同号帧占比仅 0.115，幅值比 0.126）。撤销段 29 帧上平移 0.148 m/s、偏航 0.108 rad/s，均超过阈值，`settled=false`。

**关键的世界系核对**：该段机体系 `vx` 持续为 +0.92 m/s，但世界系 `base_x` 仅从 1.249 m 到 1.331 m（+0.082 m），`base_y` 却走了 +1.712 m。逐帧 CSV 独立计算 1.82–4.8 s 窗口得到 `dx=+0.307 m`、`dy=+1.737 m`、`meas_vx≈0.922`、`meas_wz≈1.044 rad/s`、`proj_gravity_z≥−0.997`（无翻滚）。也就是说机身在持续偏航中侧向漂移，机体系前向速度「对齐」并不等于按操作者指定方向前进。五格抽帧可见机身全程明显低伏前倾、相邻帧朝向大幅变化、末帧又回到近似初始蹲姿，未见摔倒但不能判为自然步态或有效前向推进。

![平地极端：三轴打满时的持续偏航与低伏姿态](assets/operator-control-terrain-candidate/flat-extreme-frames.png)

台阶 `extreme` 跑满 5.60 s 但 `route_completed=false`：三轴段 `planar_speed=0.198 m/s`、`vx mixed`（实测 −0.061，幅值比 0.061）、`vy aligned`（0.085，幅值比 0.171）、`wz aligned`（0.138，幅值比 0.092），世界系 x 反而 −0.173 m（倒退）。抽帧可见前足反复搭在台阶棱上、机身趴伏、没有越上平台。障碍 `extreme` 三轴段 `stalled`：`planar_speed=0.003 m/s`，`vx`/`vy` 均 `mixed`（实测 0.0001／−0.002 m/s），`wz aligned` 但实测仅 0.012 rad/s（幅值比 0.008）；抽帧可见前足反复压在首块障碍上、机身几乎原地不动，与 [#173](obstacle-55mm-failure-mechanism.md) 判定的「碰障后推进中断、策略收敛到静态僵持」一致 —— 极端大杆量没有把它推过去。

![台阶极端：前足搭在台阶棱上趴伏推进](assets/operator-control-terrain-candidate/stairs-extreme-frames.png)

![障碍极端：前足反复压在障碍块上、机身原地僵持](assets/operator-control-terrain-candidate/obstacles-extreme-frames.png)

### 单轴偏航大杆量（#162 明确列出的缺口）

两组自定义序列都跑满 4.40 s、`fell=False`、`route_completed=false`，撤销段均 `settled=true`。

| 序列 | 段判定 | 有效帧 | 平面速度中位数 m/s | `wz` 判定 | `wz` 实测中位数 rad/s | 幅值比 | 同号帧占比 | x／y 位移 m |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `wz=+1.5` 持续 3 s | **stalled** | 140 | 0.058 | mixed | **+0.0448** | **0.030** | 0.593 | −0.015／−0.018 |
| `wz=−1.5` 持续 3 s | **stalled** | 140 | 0.0025 | aligned | **−0.0065** | **0.0043** | 0.979 | +0.016／−0.025 |

两组世界系位移均小于 0.03 m，机身高度最低降到 0.196 m（+wz 组），抽帧可见机身蹲低、朝向缓慢变化、四足以原地碎步为主、没有完整转向圈。注意 `wz=−1.5` 组被判为 `aligned` **只表示符号一致**：实测中位数 −0.0065 rad/s 是指令幅值的 0.43%，实质几乎不转；`+wz` 组 `agree_fraction=0.593` 落在 `mixed`，实测幅值也只有指令的 3%。这正是本轮在「判据」里补上的解释边界。

![单轴正向偏航：原地蹲伏、几乎无净转向](assets/operator-control-terrain-candidate/yaw-plus-frames.png)

![单轴负向偏航：同样原地蹲伏](assets/operator-control-terrain-candidate/yaw-minus-frames.png)

## 结论

**对问题 1**：地形续训候选相对 #162 的平地候选，在相同协议与地形上把「极端大杆量下摔倒」消掉了 —— 8 组全不摔倒、平地 `extreme` 跑满 5.60 s、三轴打满段 `vx` 与 `wz` 持续与指令同向（不再出现 #162 的 `wz opposed` 与 2.44 s 摔倒），常规平地六段全部 `aligned` 且撤销后 `settled=true`。这支持「策略在持续大杆量下仍在尝试执行指定方向／转向」，且不是靠摔倒后被动运动凑出来的：139 个有效帧全部在首次摔倒之前（本轮根本没有摔倒）。

**对问题 2**：**不成立**。#162 留下的「偏航单轴独立判读」缺口已补齐，结果是明确的负结果：单独给 `wz=±1.5 rad/s` 时两组都被判 `stalled`，实测偏航中位数只有指令幅值的 3.0% 与 0.43%，世界系位移 <0.03 m，机身蹲低原地碎步。三轴打满时 `wz` 能到 1.063 rad/s（幅值比 0.709），说明这份权重的偏航响应**依赖同时给出的前进指令**，不是可独立调用的转向控制权。此外平地 `extreme` 仍有 `vy opposed`（横移方向被反向抵消）、撤销后 `settled=false`，且机体系 `vx aligned` 与世界系净前进仅 +0.082 m 并存 —— 方向一致性不等于有效执行。

**对问题 3**：**不能**。`GOAL.md` 的「控制权归操作者」在本轮只能记为**部分支持、仍不达标**；结合 [#169](terrain-continuation-flat-retention.md) 的平地六路线 `2/6`（9 级地形续训明显牺牲平地四向能力）、[#173](obstacle-55mm-failure-mechanism.md) 的 55 mm 障碍碰障后静态僵持、以及本轮单轴偏航近乎无响应，`training-v2/policy-0600.pt` 不是主交付所需的同一份合格统一权重。[#172](held-out-terrain-generalization.md) 的 held-out `4/4` 只说明该权重在预留地形上的路线完成，不能抵消平地退化与控制权缺口。

适用条件：单一 #26 地形候选权重、三类 `development` 地形（seed 103）、固定 `regular.json` / `extreme.json` 与两组自定义单轴偏航 schedule、离线固定回放、单侧视录像、Windows CPU torch。没有使用 held-out split、没有实时手柄遥控、没有第二位成员独立交叉复核，也没有改变任何训练或评分设置。#177 在训练端诊断三轴候选的偏航响应，可为本轮的「偏航依赖前进指令」提供机制解释，但两单权重与方法不同，不互相替代。

后续值得推进：① 一份**同时通过开发地形 10 场景与平地四向／停步门控**的单一权重（#27 阶段 2 的主缺口）；② 偏航与前推进给的解耦训练或奖励，使单轴 `wz` 大杆量可被独立跟随；③ 在最终候选上复用本轮与 #162 的命令、判据与脚本，补 `GOAL.md` 要求的实时遥控录像与另一位成员的独立交叉复核。当前 [#27](https://github.com/Mtrya/go2-stride/issues/27) 仍不结项。

[本轮发布](https://github.com/Mtrya/go2-stride/releases/tag/operator-control-terrain-candidate) · [Issue #178](https://github.com/Mtrya/go2-stride/issues/178) · [判据基线 #162](https://github.com/Mtrya/go2-stride/issues/162) · [主训练 #26](https://github.com/Mtrya/go2-stride/issues/26) · [独立验收 #27](https://github.com/Mtrya/go2-stride/issues/27)
