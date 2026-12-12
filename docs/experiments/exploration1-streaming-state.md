# 探索 1：滚动内部状态、滑动窗口与无状态本体的同预算对照

[#592](https://github.com/Mtrya/go2-stride/issues/592) 按 [GOAL](../../GOAL.md) 第 1 条扩展方向，检验端到端网络能否在每个控制步滚动更新内部状态，并在多轴变速、真崎岖地形与外力扰动下改善当前动作。参照臂是滑动窗口与无状态本体策略：三臂在完全相同的配方、预算、环境数、种子与评测协议下训练，唯一差别是 `[policy]` 的 `actor_history`。

对照设计沿用 [历史流式状态记录](streaming-state-control.md) 的结论边界。那份记录里窗口臂出现过拖脚，GRU 的优势依赖种子，且只在单速平地配方上验证过；本轮把对照搬到已验证的纯本体全指令配方上，正是该记录留给后续的问题。递推结构的具体形式（对角状态空间的 input-dependent 离散化）借鉴 Motion Mamba 2.0 的"固定大小连续状态跨控制步滚动"。

## 运行配置

分支 `exp/570-exploration1-streaming-state`，基于 `configs/proprio-v3-stage-b.toml` 派生三份配方，逐项对齐，只在 `[policy]` 段不同：

| 臂 | 配方 | 关键 `[policy]` 设置 |
| --- | --- | --- |
| none | [exploration1-proprio-none.toml](../../configs/exploration1-proprio-none.toml) | 默认 MLP actor，无状态 |
| window | [exploration1-proprio-window.toml](../../configs/exploration1-proprio-window.toml) | `actor_history = "window"`、`history_size = 4`、`window_hidden_sizes = [256, 128]` |
| ssm | [exploration1-proprio-ssm.toml](../../configs/exploration1-proprio-ssm.toml) | `actor_history = "ssm"`、`history_size = 64` |

三臂统一 1024 envs × 24 步 rollout、种子 1、`--device cuda`、`sagittal_augmentation = false`。[当时的训练入口](https://github.com/Mtrya/go2-stride/blob/a0e599922c8053d850a15883ecc96c9f603341b8/src/go2_stride/genesis/train.py#L142-L143)只允许 MLP 或 GRU 使用镜像增广，因此三臂都关闭以保持可比。

本次原始训练记录的环境为 `torch==2.14.1+cu130` 和 Genesis 1.5.0。

## 预算修正（在读任何配对结果之前披露）

预注册写的是从零训练 600 次。实际跑完 600 次后三臂都只通过 `stand`（开发集 2/21，`none` 末次 reward 1.765、vx/vy/yaw RMSE 0.558/0.137/0.370），而同配方已验证底座 [#556](https://github.com/Mtrya/go2-stride/pull/556) 是**两阶段**配方（`proprio-v3-stage-a` 1000 次 + `proprio-v3-stage-b` 1800 次），收敛 reward 2.2+、开发集 10/17，其阶段 B 第 400 次也只有 2/17。600 次预算下评出来的差异只是欠训练噪声。

修正已在该 Issue 中先行登记：三臂各自从自己的 `policy-0600.pt` 用 `--init-policy` 续训 1800 次（累计 2400），`actor_history` 逐项一致，仍 1024 envs × 24 步、种子 1；配对检查点改为累计 1200/1800/2400，判据、阈值、held-out 与 demo 标记全部不动。原始 600 次的日志与检查点保留在运行目录中作为该错误的证据。续训的 `initial_checkpoint_sha256` 分别记录为 `fc50cc22…`（none）、`a1f0d4e9…`（window）、`899dc51a…`（ssm）。

```bash
D=runs-go2/exploration1
for arm in none window ssm; do
  uv run --locked --extra genesis go2-genesis-train --device cuda \
    --config configs/exploration1-proprio-$arm.toml --init-policy $D/$arm/policy-0600.pt \
    --num-envs 1024 --rollout-steps 24 --iterations 1800 --seed 1 --output $D/$arm-cont
done
for arm in none window ssm; do for ck in 0600 1200 1800; do
  cumulative=$((600 + 10#$ck))
  uv run --locked python tools/eval_acceptance.py $D/$arm-cont/policy-$ck.pt \
    $D/$arm-cont/eval/cum-$cumulative --split dev --no-video
done; done
```

训练 32–48 分钟/臂，评测约 30 秒/检查点。候选权重 SHA-256（累计 2400 检查点）：`none` `f1b2cc21…`、`window` `26162f2f…`、`ssm` `427c1a99…`。

## 结果

训练回报（mean_reward，种子 1，续训段迭代号）：

| 续训更新 | 100 | 600 | 1200 | 1800 |
| --- | ---: | ---: | ---: | ---: |
| none | 1.909 | 2.028 | 2.165 | 2.211 |
| window | 1.892 | 1.923 | 2.007 | 2.036 |
| ssm | 1.885 | 1.997 | 2.070 | 2.159 |

开发集 21 项验收和原记录的 17 项子集，配对检查点累计 1200/1800/2400。归档 `acceptance` 的 21 项不计 `extreme` 和 `ramp-platform`。

| 臂 | 累计步 | 验收 | 核心 17 | speed-change vx/vy/wz RMSE | push-left/-forward | rough | rubble | stairs |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| none | 1200 | 3/21 | 1/17 | 0.430/0.180/0.117 | F/F | F | F | F |
| none | 1800 | 7/21 | 6/17 | 0.490/0.084/0.167 | P/F | P | F | F |
| none | 2400 | 5/21 | 3/17 | 0.419/0.187/0.089 | P/F | F | F | F |
| window | 1200 | 3/21 | 1/17 | 0.463/0.188/0.163 | F/F | F | F | F |
| window | 1800 | 1/21 | 0/17 | 0.481/0.214/0.156 | F/F | F | F | F |
| window | 2400 | 6/21 | 4/17 | 0.455/0.183/0.159 | F/F | F | F | F |
| ssm | 1200 | 5/21 | 3/17 | 0.460/0.184/0.187 | F/F | F | F | F |
| ssm | 1800 | 4/21 | 4/17 | 0.477/0.129/0.132 | P/F | F | F | F |
| ssm | 2400 | 7/21 | 5/17 | 0.435/0.178/0.110 | P/F | F | F | F |

`stairs`、`rubble`、`ramp` 与全部多轴变速子段，三臂在九个格子里都没有稳定通过。三臂在累计 2400 的核心通过数分别是 3、4、5 项，互相都在相邻检查点的抖动范围内（`none` 自己在 1800 是 6 项、2400 是 3 项），没有一个臂的改善可以复现。

## 结论

按预注册判据，本轮**不采用**滚动状态。两种带历史的结构都没有同时满足开发集与诊断不退化、多轴变速 RMSE 或外力扰动通过率有可复现改善。累计 2400 时，`window` 和 `ssm` 的核心通过数分别为 4 和 5，高于 `none` 的 3。累计 1800 时两者均落后。`ssm` 和 `none` 在终态的 `speed-change` 前向 RMSE 差（0.435 对 0.419）小于同一臂相邻检查点的波动。

更需要如实说明的是**地板效应**：三臂在累计 2400 步、单阶段配方下都停在"能站能慢走、过不了台阶与多轴变速"的低能力区，核心通过数 0–6 项，与同配方已验证底座的 10/17 不可比。此区间内验收套件的分辨力主要被训练噪声占据，因此本轮结果只能支持"在该配方与该预算下，滚动状态没有带来可测量的改善"，不能支持"滚动状态在机制上无益"。

有两项差别值得拆开看。一是单阶段 2400 次低于验证底座的两阶段 2800 次，且缺少阶段 A 的步态成形。二是三臂都关闭了镜像增广，而验收的 `walk-and-trot` 检查 `trot/diagonal_trot`，配置里 `diagonal_contact` 权重为 0.0。以下诊断只改变无状态臂续训时的增广设置。

## 无状态臂只改变续训增广会怎样

诊断臂 `diag-none-aug` 与 `none` 臂**同一份起点**（`policy-0600.pt`，`initial_checkpoint_sha256` 同为 `fc50cc22…`）、同一 1024 envs × 24 步 × 1800 次续训、同一 seed 1，唯一差别是 `sagittal_augmentation = true`。该臂不计入三臂采用判据。

| 检查点 | 验收 | 核心 17 | speed-change vx/vy/wz | `walk-and-trot` 失败项 |
| --- | --- | --- | --- | --- |
| 累计 1200 | 0/21 | 0/17 | 0.436/0.210/0.151 | 站立抖动 + `trot/diagonal_trot` |
| 累计 2400 | 2/21 | 1/17 | 0.456/0.195/0.124 | `walk/vx_rmse`、`trot/vy_rmse`（**`diagonal_trot` 已通过**） |

对照 `none`（无增广）累计 2400：5/21、3/17、0.419/0.187/0.089，`walk-and-trot` 失败项含 `trot/diagonal_trot`。

无状态臂打开增广后，累计 2400 时 `diagonal_trot` 由失败转为通过，但末次 reward 为 1.877 对 2.211，`speed-change` 前向 RMSE 为 0.456 对 0.419，核心通过 1/17 对 3/17。只改增广未能让该臂脱离低能力区。这组对照没有单独改变预算或课程，无法判断哪个因素主导了低通过率。

后来 [#594 的滑窗增广对照](window-sagittal-augmentation.md)在三个检查点都未通过 `diagonal_trot`。无状态臂的这一次变化不能直接解释另两种结构的步态问题。

## 后续问题

- 滑窗的镜像增广已在 [#595](https://github.com/Mtrya/go2-stride/pull/595) 实装，见上面的对照。
- SSM 臂的 64 维隐状态没有现成的左右置换。[当前训练入口](https://github.com/Mtrya/go2-stride/blob/5592746fffe109ef9aa6a3ddadde694c019bec98/src/go2_stride/genesis/train.py#L197-L198)仍未启用 SSM 增广。可另行验证沿用 [GRU](https://github.com/Mtrya/go2-stride/blob/5592746fffe109ef9aa6a3ddadde694c019bec98/src/go2_stride/genesis/train.py#L378-L429) 的做法，用镜像输入独立递推状态。
- 若要判断两阶段配方能否改善低通过率，可参照 [#556](https://github.com/Mtrya/go2-stride/issues/556) 的两阶段配方（阶段 A 步态成形 1000 次 + 阶段 B 1800 次）逐臂重跑，再与相同预算的单阶段对照。

## 复跑

```bash
git checkout a0e599922c8053d850a15883ecc96c9f603341b8
uv sync --locked --extra genesis
D=runs-go2/exploration1
for arm in none window ssm; do
  uv run --locked --extra genesis go2-genesis-train --device cuda \
    --config configs/exploration1-proprio-$arm.toml --num-envs 1024 --rollout-steps 24 \
    --iterations 600 --seed 1 --output $D/$arm
  uv run --locked --extra genesis go2-genesis-train --device cuda \
    --config configs/exploration1-proprio-$arm.toml --init-policy $D/$arm/policy-0600.pt \
    --num-envs 1024 --rollout-steps 24 --iterations 1800 --seed 1 --output $D/$arm-cont
done
```

逐项数字从各 `summary.json` 的 `results` 读取；`speed-change` 的整体 RMSE 在 `results["speed-change"]["rollout"]`。

## 四帧以外的历史对动作有什么用

[#662 的事前判据](https://github.com/Mtrya/go2-stride/issues/662)把问题收窄到三份累计 2400 次权重。**SSM 在四次变速时都用到了较早历史，但八个事件中没有一次达到半秒跟踪改善门槛。** 这给出了比全程通过数更具体的限制。只有 seed 1，每个事件只取一个分支时刻，不据此为三种结构排名。

[Motion Mamba 2.0 的消融](https://arxiv.org/html/2611.29897)区分了递推分支与额外记忆模块，长时运动生成的改善随时长而变。这里相应地把能读取多久的历史与能否改善动作分开检验。[Neural dynamics of robust legged robots 第 2.4–2.5 节](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2024.1324404/full)分别干预内部状态和外力。这里保留真实受力轨迹及分支点的全部物理状态，只在控制器内换一次历史。

### 同一时刻怎么比较

固定原三臂各自的 `policy-1800.pt`，不训练、不选点、不跑预留。用 [5592746 的验收器](https://github.com/Mtrya/go2-stride/blob/5592746fffe109ef9aa6a3ddadde694c019bec98/tools/eval_acceptance.py)重放开发集 `speed-change`、`rough`、`rubble`、`push-left`、`push-forward`，地形种子 4919。Linux x86-64，Ryzen 7 8845HS，Python 3.13.11、NumPy 2.5.5、MuJoCo 4.1.0、PyTorch 2.15.0+cu132，CPU 两线程。归档训练日志的 PyTorch 为 2.14.1+cu130。

每个事件再用同一权重从重置跑一条替代轨迹。变速时继续上一段指令，起伏地形换为同日程平地，受推时保留变速但去掉 35 N 外力。事件后等 8 个控制步（160 ms）再分支。地形计时从几何首触向上对齐控制步，推力持续 8 步，受力开始后的下一帧输入才出现差别。按从零开始的步号，SSM 在第 46 步首次观测到地形分歧，无状态与窗口在第 50 步。表中时间为 SSM 的分支时刻。

主比较 `older` 取替代支在分支前 3 步的状态，补入真实支最近 3 帧，再给相同的当前 46 维输入。两支最近四帧完全相同。控制器从同一 MuJoCo 积分状态、同一前一动作及指令起步，之后各自闭环。比较当步 12 关节目标差的 RMS，以及 25 步内三轴速度误差。每轴误差除以该轴指令绝对值的 25% 与固定下限中的较大者（0.15 m/s、0.13 m/s、0.24 rad/s），在 25 × 3 个值上算 RMS 得到 E。停步也用这个短窗指标，正式静止判据不变。

ΔE = E(替代) − E(真实)。正值表示真实历史有利。目标差 ≥0.01 rad 记为可辨，ΔE ≥0.05 记改善，≤−0.05 记反向。事前要求同时满足两项的事件至少 5/8，变速、地形、外力各至少一次，无反向或新增跌倒。

| 事件 | 分支时刻 (s) | 目标差 (rad) | 真实 E | 替代 E | ΔE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 跑动转弯 | 2.16 | 0.0251 | 0.505 | 0.516 | +0.0114 |
| 倒退 | 4.16 | 0.1427 | 2.511 | 2.483 | −0.0284 |
| 横移 | 6.16 | 0.0379 | 1.368 | 1.362 | −0.0059 |
| 停步 | 8.16 | 0.0222 | 0.311 | 0.343 | +0.0317 |
| 连续起伏 | 1.08 | 0.0059 | 0.531 | 0.525 | −0.0060 |
| 碎块起伏 | 1.08 | 0.0055 | 0.332 | 0.325 | −0.0071 |
| 左推 | 2.46 | 0.0073 | 1.564 | 1.562 | −0.0021 |
| 前推 | 2.46 | 0.0021 | 1.452 | 1.457 | +0.0051 |

无状态和滑窗主比较在八处都逐步精确还原原轨迹。三种结构从同源状态重建（`self`）或补回 8 帧（`recent8`）也都完全一致，没有新增跌倒。若连最近 3 帧也换掉、只保留当前帧（`all`），滑窗在倒退时目标差达 0.6354 rad，ΔE 为 +0.214。SSM 转弯为 +0.066，横移为 −0.051，左推为 −0.119。近期输入确实能改变结果，方向依事件而异。

![SSM 倒退时两支的三轴实速及从分支起累计到各采样时刻的归一化误差差](assets/history-swap-reverse.png)

倒退时动作变化最大。分支后 100 ms，替代支横向速度已从约 −0.49 回到 −0.13 m/s，真实支仍为 −0.25 m/s，累计 ΔE 为 −0.269。到 300 ms，真实支向后达到 0.35 m/s，替代支仅 0.19 m/s，均未达到 0.75 m/s。两个方向的效果部分抵消，半秒总差只剩 −0.028。这个时序解释了总差为何很小，判定仍用完整半秒。

### 外力结果对接触解敏感

15 条本机参考轨迹的协议、场景、指令、采样时刻和几何首触都与归档相符。13 条通过标志相同，其中 10 条失败原因列表也相同。两条成败翻转均出现在外力场景。无状态前推由未过变过，终点 x 由 1.81 变到 4.02 m。SSM 左推由过变未过，终点 x 由 4.00 变到 3.06 m。归档与本机的三维位置差首次达到 1 mm 分别在 3.54 和 3.16 s，均晚于 2.96 s 的窗口终点。两地首帧已有微小数值差异，归档没有逐子步接触解，无法唯一归因于库版本或接触。

[补查](https://github.com/Mtrya/go2-stride/issues/662#issuecomment-7657967670)按 [#639](https://github.com/Mtrya/go2-stride/issues/639) 逐 2 ms 重建接触。对顶指同足两条正法向力都 ≥10 kN，法向竖直分量绝对值 ≤0.1 且点积 ≤−0.99。本机六条受推原轨迹中，滑窗左推和前推、SSM 左推和前推均出现对顶，最后一秒的 500 个子步均持续。滑窗左推在 2.344 s 就出现，SSM 两次分别始于 6.900 和 3.966 s，均晚于主比较窗口。

只让替代动作作用一步，再恢复真实支该步更新后的内部状态（`pulse`），保留改变后的物理状态和动作反馈。SSM 前推 ΔE 为 −0.181。该支在 2.948 s 起有 6 个子步对顶，最后一个采样前的 24 步 ΔE 已是 −0.080，对顶只出现在这一变化的末段。按[演示设置](https://github.com/Mtrya/go2-stride/pull/657)把足端接触时间常数改为 5 ms 从重置复跑，六条受推轨迹都无对顶，六条也都至少一个速度分项失败。SSM 前推 `pulse` 的 ΔE 缩到 −0.022，主比较左推和前推分别为 −0.003、−0.005。换参数也改变了分支前的轨迹，因此这次补查只说明幅度敏感。综合来看，没有依据把这份 SSM 的早期历史当作稳定的抗扰收益。

### 从共享产物复跑

[原三臂权重及评估](https://github.com/Mtrya/go2-stride/releases/tag/go2-592-exploration1)和[历史干预轨迹与脚本](https://github.com/Mtrya/go2-stride/releases/download/go2-592-exploration1/go2-state-memory.tar.gz)在同一 Release。以下命令从仓库根目录执行，输出目录须为新路径。

```bash
git checkout 5592746fffe109ef9aa6a3ddadde694c019bec98
gh release download go2-592-exploration1 -D inputs -p go2-592-exploration1.tar.gz -p go2-592-exploration1-manifest.json -p go2-state-memory.tar.gz
echo '2ccfd2c456a8eff22234b0bd459dd965c6052f665db5fe2ab44d16584096ee66  inputs/go2-state-memory.tar.gz' | sha256sum -c -
tar -xzf inputs/go2-state-memory.tar.gz -C inputs
bash inputs/state-memory/scripts/reproduce.sh inputs recheck
```

脚本先校验原包及其 117 个成员。`state/branches.csv` 含 144 条分支记录，`state/ssm_tracking.csv` 给出各采样点的实速与累计误差，`state/archive_comparison.csv` 对齐归档。每项的 `source.npz` 和各分支 NPZ 保留输入、内部状态、积分状态、动作与轨迹。`reactions` 保存受推接触解，`demo`、`demo-reactions` 是 5 ms 补查。相同数值环境可再运行 `uv run --locked python inputs/state-memory/scripts/compare.py inputs/state-memory recheck`。本机从打包件重跑，225 份 NPZ 的数组、70 份 CSV 和 23 份 JSON 全部一致。绘图另用 Pillow 13、fontconfig 及 Noto Sans CJK SC，运行 `uv run --locked --with pillow==13.0.0 python inputs/state-memory/scripts/reverse_plot.py recheck/state/ssm_tracking.csv reverse.png`。
