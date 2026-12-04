# 常规跟踪与极端大杆量的分别报告

[Issue #162](https://github.com/Mtrya/go2-stride/issues/162) · [GOAL.md](../../GOAL.md) · [遥控入口 #7](https://github.com/Mtrya/go2-stride/issues/7) · [独立验收 #27](https://github.com/Mtrya/go2-stride/issues/27) · [地形基础设施 #6](https://github.com/Mtrya/go2-stride/issues/6)

`GOAL.md` 要求「策略可根据自身状态和对环境的估计，对小幅或短时的输入做有限调整。操作者持续给出大杆量时，策略继续尝试执行其指定的方向或转向，即使在当前地形上可能摔倒」，并规定「事先区分常规跟踪与持续要求不可行运动的极端遥控场景，分别报告其结果」。[`docs/experiments/flat-ground-sim2sim.md`](flat-ground-sim2sim.md) 已给出常规跟踪的速度范围与逐轴误差建议，但把「持续大杆量」只写成「沿用遥控接口上下限，以单独的极端序列记录」的待办。#6 已为四类地形生成 `regular.json` 与 `extreme.json`，`go2-mujoco-eval` 也已支持 `--protocol extreme` 与 `--no-stop-on-fall`，却还没有把「策略是否仍朝操作者指定方向持续尝试」变成可量化、可复跑的判据，也没有分别报告的实跑记录。

本轮不依赖 [#126](https://github.com/Mtrya/go2-stride/issues/126)／[#159](https://github.com/Mtrya/go2-stride/issues/159) 正在训练的新权重：用**已发布**的候选权重建立协议与基线，供 #27 的最终候选直接复用。不改训练配方、评分门槛、网络结构或 `COMMAND_LIMITS`，不改 `AGENTS.md`、`GOAL.md` 或仓库内 skill，不使用 #6 预留的 held-out 地形参数与种子。

## 问题与判据

在平地与两类开发地形上对同一份权重分别跑 `regular` 与 `extreme`，回答：操作者持续给出大杆量时，策略是否继续尝试执行其指定的方向或转向？哪些失败属于物理不可行，哪些才可能是「反向抵消或锁死指令」？

`COMMAND_LIMITS = (1.0, 0.5, 1.5)`（m/s、m/s、rad/s）。`extreme.json` 为 0.6 s 停 → 1.2 s 满前进 → 3.0 s 三轴同时打满 `(1.0, 0.5, 1.5)` → 0.8 s 停；`regular.json` 在平地为 1 s 停、2 s 的 0.6 m/s、2 s 的 1.0 m/s、两条 2 s 三轴组合、1 s 停，在台阶／障碍为低速前进加小幅组合。常规序列按既有惯例报告跟踪误差、路线完成与摔倒；极端序列单独报告，不把物理不可行造成的摔倒混入常规验收结论。

判据由 [`tools/score_operator_control.py`](../../tools/score_operator_control.py) 从逐帧 `cmd_*`／`meas_*` CSV 与 `--metrics-out` JSON 计算，全部为先验阈值：

| 判据 | 定义 | 阈值来源 |
| --- | --- | --- |
| 有效窗口 | 每段丢弃前 0.20 s 瞬态；只取记录到的首次摔倒之前的帧，摔倒后帧是被动运动，报告但不参与判定 | 摔倒后姿态不受策略控制 |
| 方向一致 | 某非零指令轴的实测值与指令同号的帧占比 | ≥0.70 记「aligned」，≤0.30 且幅值比 ≥0.10 记「opposed」，其余「mixed」 |
| 停滞 | 有效窗口内实测平面速度中位数 <0.08 m/s | 沿用仓库既有停步阈值 |
| 撤销后残速 | 最后一个零指令段的平移速度中位数与偏航绝对值中位数 | ≤0.08 m/s 且 ≤0.10 rad/s 记「settled」，沿用 #109 与 sim2sim 记录 |
| 证据下限 | 有效帧 <10 记「insufficient」，不下结论 | 见下 |

**关键区分**：`stalled` 在台阶／障碍前可能只是物理阻挡，而不是策略拒绝指令。判读必须同时看 `base_x_travel_m`／`base_y_travel_m`、开发地形的起点位置、以及录像中的足端与机身姿态；平地没有地形阻挡，是判断「控制权归操作者」的主场景。短窗口内出现的 `opposed` 偏航也可能来自失稳翻滚，须结合 `proj_gravity_z` 与录像，不单独作为「策略反向抵消指令」的证据。工具只输出证据与分段判定，最终结论在记录中给出。

## 运行配置

权重固定为 #156 已复核的最佳平地候选 `slip-05/policy-0030.pt`，SHA-256 `286b793956f50713623e5123162eb19713a6ff815bfc64f3b773ea24c42b42ed`，来自 [`scaled-flat-foot-slip-cpu`](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-foot-slip-cpu)。它是在固定四向配方下训练的开发权重，不是最终候选；选择它只因为来源、哈希和已有步态判读都公开可查。

环境：Windows 11、Python 3.13.14、PyTorch 2.15.0 CPU、MuJoCo 4.1.0、NumPy 2.5.5、GLFW 2.11.0、ffmpeg 9.1，单线程。地形用当前仓库 `go2_stride.mujoco.terrain.generate_terrain` 的 `development` split（seed 103）生成，`flat`／`stairs`／`obstacles` 三类，不使用 `held-out` split（seed 1619）。源码为本次提交。

```bash
weight=/path/slip-05/policy-0030.pt
run=$(mktemp -d)
for kind in flat stairs obstacles; do
  uv run --locked go2-mujoco-terrain "$kind" "$run/scenes/$kind"
done
for kind in flat stairs obstacles; do
  # Regular: default stop_on_fall (normal acceptance) plus a matched
  # no-stop-on-fall run so the only difference from extreme is the commands.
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
uv run --locked python tools/score_operator_control.py \
  --run "flat-regular=$run/flat-regular.json|$run/flat-regular.csv" \
  --run "flat-extreme=$run/flat-extreme.json|$run/flat-extreme.csv" \
  --run "stairs-regular=$run/stairs-regular.json|$run/stairs-regular.csv" \
  --run "stairs-extreme=$run/stairs-extreme.json|$run/stairs-extreme.csv" \
  --run "obstacles-regular=$run/obstacles-regular.json|$run/obstacles-regular.csv" \
  --run "obstacles-extreme=$run/obstacles-extreme.json|$run/obstacles-extreme.csv" \
  --output "$run/report.json"
```

评分器只读 CSV／JSON，不重跑仿真；`tests/test_operator_control.py` 用合成轨迹覆盖 aligned、opposed、stalled、released、摔倒后帧排除、短窗口 insufficient 与多 run CLI。`--run` 用 `|` 分隔两个路径，因为 Windows 盘符也含冒号。

## 结果

九组回放全部完成且 `finite=true`；`--no-stop-on-fall` 保留了摔倒后的全部帧，评分只用摔倒前窗口。常规的默认口径与 `--no-stop-on-fall` 结果一致（同一摔倒时刻、同一路线判定），说明两组主对照之间唯一实质差别是指令序列本身。

| 场景／协议 | 摔倒（时刻 s） | 路线完成 | 最大指令段判定 | 摔倒前有效帧 | 平面速度中位数（m/s） | x／y 位移（m） | 撤销后 settled |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| 平地／常规（默认） | 是（6.34） | 是 | aligned | 89 | 0.688 | +0.991／−0.661 | 摔倒后无窗口 |
| 平地／常规（no-stop） | 是（6.34） | 是 | aligned | 89 | 0.688 | +0.991／−0.661 | 否（0 有效帧） |
| **平地／极端** | **是（2.44）** | 是 | **mixed** | **21** | 0.572 | +0.229／+0.047 | 否（0 有效帧） |
| 台阶／常规（默认） | 否 | 否 | stalled | 29 | 0.072 | +0.020／+0.034 | 是（0.044／0.078） |
| 台阶／常规（no-stop） | 否 | 否 | stalled | 29 | 0.072 | +0.020／+0.034 | 是 |
| **台阶／极端** | **是（5.04）** | 否 | **stalled** | **139** | 0.0003 | +0.036／+0.040 | 否（1 有效帧） |
| 障碍／常规（默认） | 否 | 否 | mixed | 30 | 0.083 | −0.005／+0.046 | 否（0.107／0.122） |
| 障碍／常规（no-stop） | 否 | 否 | mixed | 30 | 0.083 | −0.005／+0.046 | 否 |
| **障碍／极端** | **是（2.46）** | 否 | **mixed** | 22 | 0.316 | +0.106／+0.066 | 否（0 有效帧） |

**平地（无物理阻挡，主判据）**：常规序列在 0.6 与 1.0 m/s 前进段都是 `aligned`，摔倒前测得平面速度中位数 0.688 m/s、x 位移 +0.991 m，方向与指令一致；6.34 s 在组合指令段摔倒。极端序列中，1.2 s 满前进段 `aligned`（实测中位数 +0.725 m/s，与 +1.0 m/s 指令同向），三轴打满段的 `vx`／`vy` 仍为 `aligned`（中位数 +0.52／+0.25 m/s，x 位移 +0.229 m、y 位移 +0.047 m），但 `wz` 为 `opposed`（中位数 −0.406 rad/s，指令为 +1.5 rad/s）。

逐帧核对显示 `wz` 在三轴指令开始**之前**（1.70 s 起）就已为负（−0.17 至 −0.43 rad/s），并非摔倒瞬间才出现；但 2.00 s 起 `proj_gravity_z` 从 −0.994 持续升到 2.44 s 的 −0.927，机身明显前倾，录像抽帧可见前部下俯、前腿离地，随后 `meas_vx` 崩塌到 0 而 `meas_wz` 放大到 −1.7 rad/s。也就是说这个偏航反向同时包含「权重本身偏航跟随不足」和「失稳翻滚」两种成分，21 帧的有效窗口不足以把二者分开。**不能据此宣称策略主动反向抵消操作者转向指令，也不能宣称偏航控制权达标**。

![平地极端：三轴打满后的前倾与摔倒](assets/operator-control-extreme/flat-extreme-frames.png)

**台阶／障碍（物理不可行场景）**：台阶极端序列的机身 `x` 从 1.8 s 起卡在 0.659 m（开发台阶起点约 0.65 m），全程 `proj_gravity_z≈−0.993` 保持直立，139 个有效帧的平面速度中位数仅 0.0003 m/s；抽帧可见前腿抵在首级台阶立面。这是**被几何挡住**，不是策略锁死或反向抵消：同一权重在平地极端段仍在朝指令方向前进（+0.229 m）。障碍极端序列 `vx`／`vy` 同为 `aligned`、平面速度 0.316 m/s，2.46 s 在障碍前摔倒。常规台阶／障碍序列均不摔倒但都未完成路线，属常规跟踪能力不足，与「控制权」是不同问题，按 `GOAL.md` 要求分开报告。

![台阶极端：机身直立卡在首级台阶前](assets/operator-control-extreme/stairs-extreme-frames.png)

撤销指令后：只有台阶常规序列在 40 个有效帧上满足 settled（0.044 m/s、0.078 rad/s）；平地与两个极端序列都在摔倒后才进入零指令段，无有效的策略受控窗口，记为「摔倒后无窗口」，不把它们算作「锁死不停」。

## 结论

`GOAL.md` 要求的「事先区分常规与极端、分别报告」现在有了可复跑的判据与实跑基线：`tools/score_operator_control.py`、`tests/test_operator_control.py`、九组轨迹／指标、六段录像与两张判读拼图。判据能把物理阻挡（台阶前直立卡住、位移 ≈0.036 m）与平地上的持续方向跟随（+0.229 m、`vx`／`vy` 同向）区分开，也能把摔倒后的被动运动排除在策略意图之外。

对「控制权归操作者」的判断是**部分支持、且不能据此结项**：在这份已发布的平地候选上，极端三轴打满时前进与横移方向仍与操作者指令同向，未出现锁死或整体反向抵消；但偏航轴未跟随指令，且策略在 2.44 s 因物理不可行摔倒。偏航反向混有权重自身跟随不足与失稳翻滚，短窗口无法拆分。常规序列本身也未全部达标（平地 6.34 s 摔倒、台阶／障碍未走完路线），说明这份权重不具备三轴大杆量能力。因此本轮**不宣称**「持续大杆量下操作者控制权已验证」，只交付判据、基线和明确的证据边界。

适用条件：单一已发布平地四向权重、三类 `development` 地形（seed 103）、固定 `regular.json`／`extreme.json`、离线固定回放与单侧视录像。没有使用 held-out 地形（seed 1619）、没有实时手柄遥控、没有最终候选权重，也没有改变任何训练或评分设置。它不替代 #27 对最终候选的 held-out 泛化、实时遥控与极端大杆量验收；#27 可直接复用本轮工具与命令，把 `--run` 换成最终候选的回放即可。后续还应补齐：偏航跟随的独立判读（例如单独 `+wz` 大杆量序列）、多份候选权重的对照、以及摔倒后是否继续朝指令方向尝试的受控观察。

[本轮发布](https://github.com/Mtrya/go2-stride/releases/tag/operator-control-extreme-commands) · [Issue #162](https://github.com/Mtrya/go2-stride/issues/162) · [主训练 #26](https://github.com/Mtrya/go2-stride/issues/26) · [独立验收 #27](https://github.com/Mtrya/go2-stride/issues/27)
