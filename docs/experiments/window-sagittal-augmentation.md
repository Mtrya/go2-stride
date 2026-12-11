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

<!-- RESULTS_PLACEHOLDER -->

## 结论

<!-- CONCLUSION_PLACEHOLDER -->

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
