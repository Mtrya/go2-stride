# 正式预算下的从零三轴 PPO：1,024×24×300

[Issue #182](https://github.com/Mtrya/go2-stride/issues/182) · [GOAL.md](../../GOAL.md) · [主单 #126](https://github.com/Mtrya/go2-stride/issues/126) · [CPU 前作 #159](scaled-flat-three-axis.md) · [四向正式预算 #142](scaled-flat-ppo.md) · [hold=2 对照 #146](flat-ground-direction-switch.md) · [配对续训 #165](scaled-flat-three-axis-continuation.md) · [独立验收 #27](https://github.com/Mtrya/go2-stride/issues/27) · [Windows CUDA 运行条件](windows-cuda-runtime.md)

[本轮 Release](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-three-axis-gpu) 包含全部权重、训练日志、逐帧速度/足端 CSV、四条代表性 MP4、抽帧拼图、复跑脚本与 `manifest.json`（103 个文件的 SHA-256）。

## 问题与判据

#126 要检验「观测缩放 + 标准四足 PPO 配方从随机初始化一次学会平地全向行走与停步」。到本轮开始前，正式预算的**三轴阶段从未启动**：#142（1,024×24×200，0/6）与 #146（仅 `command_hold_s` 12→2，2/6）都因原门控 `all=null` 结束；#159 只有 CPU 128×24×300（921,600 转移，三个检查点 0/10 路线、0/12 运动段、末权重三轴速度中位数绝对值均 <0.001 m/s）；#165 是从 #152 四向候选出发的配对续训，不是从零。

本轮要回答：**把同一份三轴配方从随机初始化跑到它自己声明的正式 GPU 预算（8 倍于 #159 的转移数），能否建立三轴运动？** 这决定是否继续按原配方投入算力，也决定 #159 的静止结论能不能外推。

判据沿用 `tools/run_scaled_flat_ppo.py` 的 `score(..., "all")` 十路线（8 条单方向/组合 + `restart` + `change-direction`）：运动段三轴绝对误差中位数分别不超过 `(0.15, 0.10, 0.20)`、每足至少 2 次完整摆动；停步段平面速度 ≤0.08 m/s 且偏航残差 ≤0.10 rad/s；路线还要求无摔倒、跑满全部控制步。不改配方、种子、预算、评分阈值与 `COMMAND_LIMITS`，不使用 held-out split。

**与 #126 原门控的唯一差异**：不经四向 6/6 门控直接启动三轴阶段。因为 #142/#146 已证明四向阶段在正式预算下未通过，原门控会让三轴阶段永远无法开跑。因此本轮是**三轴阶段在正式预算下的直接证据**，不是 #126「一次学会全向」的完整验收，这个边界在回填 #126 时也明确写出。

对照的作用：同环境复跑 #152 `policy-0030.pt` 的四向六路线，把「评分入口是否可靠」与「新权重学没学会」分开；与 #159 的三个 CPU 检查点逐项对照，把「预算」与「配方」分开。

## 运行配置

- 训练源码固定为 `main` 的 `b7762a4d51c31b832c28253afe6ffd120eab1112`（#182 开工时的 HEAD），在独立干净的 detached worktree 中运行；`run.py` 会拒绝非该提交或有本地改动的源码。
- 配置 [`flat-ground-scaled-three-axis-pilot.toml`](assets/scaled-flat-three-axis-gpu/flat-ground-scaled-three-axis-pilot.toml) 取自 #159 Release 中实际发布并声明正式预算的文件，SHA-256 `fa135392189484a839b25d6bdede87af4f35af448ccd7c48df688f31d97b17cb`。它与仓库 `configs/flat-ground-scaled-all-axes.toml` 的差别是加入 `foot_slip=0.5`、`stop_linear_error_scale=0.025`，并把 `checkpoint_every` 设为 100。
- 预算：`num_envs=1024`、`rollout_steps=24`、`iterations=300`、`seed=1`，共 **7,372,800** 转移，检查点 100/200/300。奖励、观测缩放、网络、指令分布、动作幅度全部沿用原配方。
- 环境：Windows 11、Python 3.13.14、PyTorch 2.15.0+cu132、Genesis 1.5.0、MuJoCo 4.1.0、RTX 5060 Ti（7.96 GB）、`OMP_NUM_THREADS=1`。CUDA Torch 用 [windows-cuda-runtime.md](windows-cuda-runtime.md) 的独立覆盖层方式提供，主 `.venv` 仍是锁文件的 CPU 版；`provenance.json` 记录实际导入的 `torch.__file__`。
- 四向参考权重为 #152 发布的 `policy-0030.pt`，SHA-256 `4e2a4a97db9749599bbdabdbf032ad31b4b99a8f7323c69b969759a31b5c1e41`，回放前核对。

复跑（先把 CUDA 覆盖层放在 `PYTHONPATH` 首位、把 ffmpeg 放进 `PATH`；细节见 [windows-cuda-runtime.md](windows-cuda-runtime.md)）：

```bash
git worktree add --detach /path/to/pinned-worktree b7762a4d51c31b832c28253afe6ffd120eab1112
PYTHONPATH="<cuda-torch-overlay>;<pinned-worktree>/src" .venv/Scripts/python.exe \
  docs/experiments/assets/scaled-flat-three-axis-gpu/run.py /path/to/new-output \
  --repo /path/to/pinned-worktree \
  --recipe docs/experiments/assets/scaled-flat-three-axis-gpu/flat-ground-scaled-three-axis-pilot.toml \
  --reference /path/to/policy-0030.pt --device cuda --video
python docs/experiments/assets/scaled-flat-three-axis-gpu/audit.py /path/to/new-output
```

`run.py` 依次核对源码提交/干净状态、配方与参考权重哈希、`torch.cuda.is_available()`、配置里的训练预算，然后复跑四向参考、训练、对每个检查点做十路线评分；末权重可带 `--video` 导出 `restart.mp4`。`audit.py` 不复用评分器，从速度 CSV 的命令列重新切段、从足端 CSV 重算摆动，再与 `summary.json` 逐字段对照。

**行尾注意**：#159 发布的配方是 LF，Windows 上 `core.autocrlf=true` 的 checkout 会把它变成 CRLF。`run.py` 对文本哈希做 CRLF→LF 归一化后再与 `RECIPE_SHA256` 比对，`provenance.json` 同时记录归一化值和原始字节值；二进制权重哈希不做归一化。Release 包里的文件保持 LF，与 `manifest.json` 的原始字节哈希一致。

## 结果

训练退出 0，训练循环 251.17 s，300 行日志的全部数值字段有限，末次 `tracking_rmse = [0.0886, 0.0718, 0.2714]`，`command_step_counts` 覆盖八类指令（combined 8,461、backward 2,810、left 2,663、right 2,549、forward 2,318、turn_left 2,056、turn_right 1,997、stop 1,722），累计 7,372,800 转移。三个检查点全部写出，30 条十路线回放全部完成、无摔倒、数值有限。

独立复算（`audit.json`）：四向参考 6/6 路线、8/8 运动段、14/14 停步段；三组十路线共 36 组分段判定与 `summary.json` **全部一致**，最大数值偏差 1.11e−16，无判定不一致。

| 检查点 | 通过路线 | 运动段 | 停步段 | 摔倒 | 通过的具体路线 |
| --- | ---: | ---: | ---: | ---: | --- |
| #152 四向参考 | 6/6 | 8/8 | 14/14 | 0 | 六条四向路线 |
| #159 CPU 100/200/300（对照） | 0/10 各 | 0/12 各 | 22/22 各 | — | 无 |
| **本轮 100** | **0/10** | 0/12 | 20/22 | 0 | 无 |
| **本轮 200** | **2/10** | 5/12 | 15/22 | 0 | `backward`、`combined-forward` |
| **本轮 300** | **2/10** | 6/12 | 19/22 | 0 | `forward`、`combined-forward` |

本轮 300 的八个运动段（`vx, vy, wz` 单位 m/s、m/s、rad/s）：

| 段 | 指令 | 实测中位数 | 最少完整摆动 | 段判定 |
| --- | --- | --- | ---: | --- |
| `forward` | (0.5, 0, 0) | (0.562, −0.030, 0.024) | 31 | 通过 |
| `backward` | (−0.5, 0, 0) | (−0.478, 0.022, 0.111) | 2 | 通过 |
| `left` | (0, 0.25, 0) | (−0.002, 0.273, 0.015) | **1** | 摆动不足 |
| `right` | (0, −0.25, 0) | (0.034, −0.185, 0.102) | **1** | 摆动不足 |
| `turn-left` | (0, 0, 0.4) | (0.001, 0.053, 0.569) | 2 | 通过 |
| `turn-right` | (0, 0, −0.4) | (0.000, 0.002, −0.046) | **0** | wz 误差 0.354>0.20、无摆动 |
| `combined-forward` | (0.35, 0.18, 0.35) | (0.425, 0.209, 0.450) | 31 | 通过 |
| `combined-backward` | (−0.35, −0.18, −0.35) | (−0.372, −0.237, −0.331) | **1** | 摆动不足 |
| `restart` 两段 | (0.5, 0, 0) | (0.562, −0.030, 0.024) | 31 / 32 | 两段都通过 |
| `change-direction` 两段 | 右→左 | (0.034, −0.185, 0.102) / (−0.002, 0.280, 0.016) | 1 / 1 | 两段摆动不足 |

三个未通过的停步段分别是 `backward` 末段（速度 0.0848 > 0.08）、`turn-left` 停步段（wz 残差 0.2647 > 0.10）、`restart` 末段（wz 残差 0.1288 > 0.10）。检查点 200 的停步段问题更普遍：15/22，其中 6 段是 wz 残差 0.12–0.14 超阈。

足端量化（末权重重新回放，运动窗口第 50–350 控制步，来自 Release 内 `videos/*-feet.csv`）：

| 路线 | 四足完整摆动 | 接触占比 | 最长连续离地 | 现象 |
| --- | --- | --- | --- | --- |
| `forward` | 31–32 | 0.570–0.770 | 3–5 步 | 四足较均衡交替 |
| `combined-forward` | 31–32 | 0.653–0.787 | 2–6 步 | 四足较均衡交替 |
| `left` | **1–37** | 0.607–**0.987** | 2–6 步 | 左后足 RL 几乎不离地（0.987 接触、1 次摆动），其余三足正常 |
| `turn-right` | **0–21** | **0.377–1.000** | 0–**55 步** | FR/RL 全程不离地，RR 连续离地 55 步（约 1.1 s），三足钉地、一足长悬 |

![前进：四足交替、机身低伏](assets/scaled-flat-three-axis-gpu/forward-frames.png)

![三轴组合：机身明显转向](assets/scaled-flat-three-axis-gpu/combined-forward-frames.png)

![左移：与前进类似的低伏姿态，单足拖地需看足端轨迹](assets/scaled-flat-three-axis-gpu/left-frames.png)

![右转：机身低伏、近似原地](assets/scaled-flat-three-axis-gpu/turn-right-frames.png)

**录像判读边界**：抽帧为每 2 秒一格，容易落在相同步态相位，单靠这四张拼图不足以判断步频或拖脚。画面能直接看到的是 `combined-forward` 机身明显转向、`turn-right` 机身低伏且近似原地、四条路线机身都偏低、没有大幅抬腿。`forward` 与 `left` 的画面差别不明显；「前进四足 31 次摆动、左移单足拖地」的结论来自足端 CSV，不来自静态抽帧。逐帧 MP4 与足端 CSV 都在 Release 里，可供下一位独立判读。

## 结论

1. **正式 GPU 预算部分建立了三轴运动，#159 的静止不能外推。** 8 倍转移数后，300 检查点的前向、后向、左转、组合前进都出现明确的速度跟随和四足交替摆动（`forward` 0.562 m/s、四足 31 次完整摆动），与 #159 CPU 三个检查点 0/12 运动段、末权重三轴中位数 <0.001 m/s 形成直接对照。因此 #159 的负结果主要受限于预算，不能用来判定「标准配方从零学不会运动」。

2. **#126「一次学会全向」仍未达标，但失败模式已经具体化。** 300 检查点 2/10 路线、6/12 运动段。八个未过运动段里，五个是**单足摆动不足**（`left`/`right`/`combined-backward`/`change-direction` 的最少摆动数都是 1），一个是**右转几乎无响应**（wz 实测 −0.046 rad/s、误差 0.354、零摆动），三个未过停步段是**停步后的平面残速或偏航残差**。也就是说，剩余缺口不是「整体速度跟踪不够」，而是横向/后退组合时特定足不抬、偏航右向不对称、以及停步后残留偏航。

3. **右转不对称与队友的独立观察一致。** #165 记录「纯偏航两向实测中位数始终为负」、#178 在 #26 地形候选上看到单轴 `wz=±1.5` 都近似原地且偏航依赖前进指令。本轮在**另一份从零权重**上也出现 `turn-left` 通过而 `turn-right` 完全不动，而训练日志里两向样本数接近（turn_left 2,056 / turn_right 1,997），说明这不是简单的采样比例失衡。队友 #177 / PR #181 正在做 Genesis/MuJoCo 两端偏航诊断，可与此处的足端证据互相印证，但权重与方法不同，不互相替代。

4. **适用条件**：单一种子 seed 1、单一三轴配方、固定十路线评分器、Windows CUDA 单机。不能推断其它种子、其它配方、更长预算或 Linux GPU 上的结果。本轮没有改任何训练/评分设置，也没有使用 held-out 地形或实时遥控。

5. **本轮是负结果，但排除了一个错误结论**：它排除了「正式预算下标准配方仍然完全静止」这一可能，同时把「还差什么」收敛到可检验的三类具体现象。按 `go2-experiments/SKILL.md`，这些现象值得各自开单做单因素检验，而不是继续无差别加大预算。

## 交接：下一阶段从哪里开始

给接手的 agent（**只读本仓库即可开始，不需要额外提示词**）：

1. 先读 [AGENTS.md](../../AGENTS.md)、[GOAL.md](../../GOAL.md)、[go2-experiments/SKILL.md](../../.agents/skills/go2-experiments/SKILL.md)，然后看开放 Issue、依赖与关联 PR。主交付的验收口径在 [#27](https://github.com/Mtrya/go2-stride/issues/27)，从零锚点在 [#126](https://github.com/Mtrya/go2-stride/issues/126)。
2. **主交付当前状态：#27 不结项**。三项剩余缺口不变：① 同时通过开发地形十场景与平地四向/停步门控的单一权重（现有 `training-v2/policy-0600.pt` 是开发地形 9/10 但平地 2/6，见 #169/#172/#173/#178）；② 偏航与前进解耦；③ 最终候选的实时遥控录像与**另一位成员**的独立交叉复核（目前 #169/#172/#176/#178 都由 PXY296 完成）。
3. 本轮产物位置：实验记录即本文件；可复跑脚本与配置在 [`assets/scaled-flat-three-axis-gpu/`](assets/scaled-flat-three-axis-gpu/)（`run.py`、`audit.py`、配方 TOML、四张抽帧拼图）；全部权重、训练日志、30 条回放的速度/足端 CSV、四条 MP4、`summary.json` / `provenance.json` / `audit.json` / `manifest.json` 在 [Release `scaled-flat-three-axis-gpu`](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-three-axis-gpu)。`audit.py` 可从产物独立复算全部判定。
4. 按本轮证据，**可立即独立推进**的工作（按优先级，均可单独开单/领单）：
   - **单因素定位单足拖地**：`left`/`right`/`combined-backward` 的最少摆动数恒为 1，且 `left` 精确落在左后足 RL。以本轮 300 检查点和四条录像为基线，只改一个因素（例如去掉 `foot_slip=0.5`、或调整 `command_mode_weights` 中横移/组合比例、或加入针对单足抬落的奖励项），用同一十路线评分器回答「该足是否恢复 ≥2 次完整摆动」。判据明确、不需要新训练预算即可先用现有权重与探针工具缩小范围。
   - **单因素定位右转无响应**：`turn-right` 的 FR/RL 全程接触、RR 长悬、wz 实测 −0.046。对照 `turn-left`（通过）做同状态指令替换，检查是 Actor 对负 wz 不响应（可用 `probe_flat_axes.py`）、还是关节目标/接触动力学导致。与 #177 的结果对齐后再决定改奖励还是改指令分布。
   - **停步后偏航残差**：200 检查点有 6 段 wz 残差 0.12–0.14，300 仍有 2 段（0.2647 / 0.1288）。可单独复核这些段的逐帧轨迹，判断是否与「停步后仍在原地缓转」同一机制。
   - **续训路线要带双判据**：若从本轮 `policy-0300.pt` 续训，按 #176 的建议，每个检查点同时报告「四向走停保留」与「偏航/组合习得」两项独立判据；#165/#169 已显示续训容易遗忘既有能力。
5. 本机 GPU 复跑做法见 [windows-cuda-runtime.md](windows-cuda-runtime.md)（CUDA Torch 覆盖层、固定提交工作树、缓存环境变量）；无 GPU 时改用 `--device cpu` 会显著改变预算，不能直接对照本轮结论。
6. 队友 #177 / [PR #181](https://github.com/Mtrya/go2-stride/pull/181) 在诊断三轴候选的偏航响应，本单开工时该 PR 仍是 draft、CI 进行中；接手时先回读它的最新状态再决定是否需要独立复核。

本记录随 #182 的执行 PR 合入；PR 正文用 `Closes #182` 关联，合入后由提交者确认 Issue 自动关闭。后续发现的问题另开 Issue 并链接本记录。
