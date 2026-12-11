# 滑动窗口 actor 的镜像增广支持（#594）

对应 Issue：[#594](https://github.com/Mtrya/go2-stride/issues/594)。本题解除 [#592](exploration1-streaming-state.md) 记录的配方不可比限制：此前 `sagittal_augmentation` 只对 MLP 与 GRU actor 成立，滑动窗口臂只能关增广训练，而验收的 `walk-and-trot` 依赖左右对称建立的 `diagonal_trot`，导致"无状态 vs 滚动状态"的对照里混入了增广有无这一混杂因素。

## 实现

窗口 actor 的状态 `(B, history_size-1, actor_obs_size)` 存的是过去若干帧观测，最后一维就是观测特征。`Go2SagittalReflection.actor` 按 `dim=-1` 对观测分段施加左右交换与符号翻转，因此可以直接对整块 3D 窗口状态逐帧反射；镜像样本与原样本走同一网络，PPO 现有的"反射样本复用原似然与优势"路径无需改动。

改动只有三处，且都不触及无增广路径：

1. `src/go2_stride/genesis/train.py`：增广 actor 白名单加入 `window`；窗口臂的 `mirrored_actor_state` 用 `reflection.actor(initial_state)` 逐帧反射初始化（初始全零时与旧的零初始化等价，显式表达更安全），GRU 仍保持零初始化（学到的隐状态无固定左右变换）。
2. `src/go2_stride/rl/ppo.py`：PPO 构造的增广校验加入 `window`；状态形状校验的错误信息改为通用的 "mirrored actor state"（校验逻辑本身对窗口 `(B, H-1, F)` 已成立）。
3. SSM 不在白名单内：其状态是学到的隐状态，不能由观测置换精确导出，镜像不可定义。

## 测试

新增 `tests/test_window_sagittal_augmentation.py`：

- 窗口状态逐帧反射、反射对合；反射观测序列从反射初始缓冲在禁用增广的网络上逐帧 streaming，与 `sequence_distribution` 一致。
- window PPO 增广整序列配对：minibatch 后半是前半的镜像，carry 是镜像窗口状态，done 逐序列一致；`mirrored_samples_per_epoch` 与样本数相符。
- 无增广 window 路径逐项不变：不带 reflection 时 `initial_mirrored_actor_state=None`、序列与 streaming 一致、update 正常且不产生镜像指标。
- 真实训练入口：window + `sagittal_augmentation=true` 的最小配方从 CLI 跑通，`config.json` 记录增广开启，`training.jsonl` 记录 `mirrored_samples_per_epoch = envs × steps`。

验证：新测试 4 项 + 相关回归（policy history / height grid / sagittal reflection / ppo / genesis training）共 39 passed；`ruff check` 与 `git diff --check` 通过；RTX 5060 Ti 全规模 GPU 冒烟（1024 envs × 24 步）`mirrored_samples_per_epoch=24576`，确认增广在真实训练规模生效。

## 公平对照（判据在读结果前登记）

问题：窗口臂现在能在同一增广条件下训练，它相对无状态臂是否有可复现收益？

配对设计沿用 #592 的三臂口径（同配方、1024 envs × 24 步、seed 1、累计 2400 次），新增窗口增广臂：

- **新臂 window+aug**：`configs/exploration1-proprio-window-aug.toml` 与 #592 的 window 臂逐项相同，仅 `sagittal_augmentation=false→true`；from-scratch 600 次，再从自身 `policy-0600.pt` 续训 1800 次。
- **对照 window-cont**：#592 归档 `go2-592-exploration1` 中的 window 无增广臂（累计 2400，6/21）。隔离"增广对窗口臂的影响"。
- **对照 diag-none-aug**：#592 归档中的无状态增广臂（累计 2400，2/21）。回答"都开增广时窗口能否与无状态臂可比"。

判据：同一验收器（21 项开发 + `walk-and-trot` / `speed-change` 子项）。若 window+aug 在 `diagonal_trot` 与多轴变速上相对 window-cont 有可复现改善且核心 17 项不退化，记正结果；若仍在 #592 的低能力地板区、差异小于相邻检查点抖动，记不确定/负结果，不声称滚动状态有收益。不跑 held-out 筛选、不拼接不同权重、不移动 demo 标记。

## 结果

训练在 RTX 5060 Ti 上完成：阶段1 from-scratch 600 次（14m25s），阶段2 从自身 `policy-0600.pt` 续训 1800 次（42m33s），累计 2400 次；全程 `mirrored_samples_per_epoch=24576`（1024×24），末段 `mean_reward=2.19`。三个续训检查点（累计 1200/1800/2400）用同一 `eval_acceptance.py --split dev --no-video` 打分。`acceptance` 口径排除 `extreme`（operator）与 `ramp-platform`（supplementary），故与逐 case 计数差 1。

| 臂 | 增广 | acceptance | `walk-and-trot` trot | `speed-change` 失败相位 |
| --- | --- | --- | --- | --- |
| diag-none-aug（none，#592 归档） | ✓ | 2/21 | vy_rmse（**已过 diagonal_trot**） | run / reverse / lateral |
| window-cont（window，#592 归档） | ✗ | 6/21 | diagonal_trot | turn-running / reverse / lateral |
| window+aug cum-1200 | ✓ | 4/21 | diagonal_trot | reverse / lateral |
| window+aug cum-1800 | ✓ | 3/21 | diagonal_trot | reverse / lateral |
| window+aug cum-2400 | ✓ | **7/21** | diagonal_trot | reverse / lateral（stand 退化为 joint_speed_rms） |

window+aug 通过的 7 项：`stand`、`stop-after-lateral`、`stop-after-yaw`、`height`、`high-speed-slalom`、`high-speed-whip`、`ramp-sprint-through`。

## 结论

**能力交付成立，科学性判据为不确定/负结果。**

- 工程目标达成：window actor 现可在 `sagittal_augmentation=true` 下从正常入口完整训练，增广在全规模生效，checkpoint 可被验收器加载打分；无增广路径逐项不变。这解除了 #592 记录的配方混杂。
- 但按读结果前登记的判据，**不声称滚动状态带来可复现收益**：
  1. window+aug 终态 7/21 相对 window-cont 6/21 净 +1，而 window+aug 相邻检查点从 cum-1800 的 3/21 跳到 cum-2400 的 7/21，抖动幅度 4 远大于 +1，差异小于噪声。
  2. 关键判据 `diagonal_trot` **未修复**：window-cont 与全部 window+aug 检查点的 trot 都卡在 `diagonal_trot`。值得注意的是 none+aug（diag-none-aug）的 trot 反而过了 `diagonal_trot`（仅卡 vy_rmse）——增广在 none 架构上建立了左右对称，却没能在 window 架构上复制这一效果。
  3. `speed-change` 多轴变速只有 `turn-running` 从 window-cont 的失败转为通过，`reverse`/`lateral` 仍失败，且终态 `stand` 相位退化为 `joint_speed_rms`。
- 与 diag-none-aug 2/21 的对比不能解读为窗口优于无状态：window-cont 本身（无增广）就有 6/21，高于 none+aug，差异来自架构与配方而非增广。
- 综合：本实验排除了"给窗口臂开镜像增广即可修复 `diagonal_trot` / 带来稳定增益"这一假设。这与 #592 的三臂负结果一致，进一步支持"奔跑步态与对角小跑的瓶颈不在左右对称增广"。不移动 demo 标记，不据此宣称探索方向 1 有正收益。两种结果均如实归档，供后续从奖励/课程侧而非增广侧继续排查。

## 复跑

```bash
git checkout feature/window-sagittal-augmentation-594
D=runs-go2/exploration1
uv run --locked --extra genesis go2-genesis-train --device cuda \
  --config configs/exploration1-proprio-window-aug.toml \
  --num-envs 1024 --rollout-steps 24 --iterations 600 --seed 1 --output $D/window-aug
uv run --locked --extra genesis go2-genesis-train --device cuda \
  --config configs/exploration1-proprio-window-aug.toml --init-policy $D/window-aug/policy-0600.pt \
  --num-envs 1024 --rollout-steps 24 --iterations 1800 --seed 1 --output $D/window-aug-cont
for ck in 0600 1200 1800; do
  uv run --locked python tools/eval_acceptance.py $D/window-aug-cont/policy-$ck.pt \
    $D/window-aug-cont/eval/cum-$ck --split dev --no-video
done
```
