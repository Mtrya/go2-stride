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

三臂统一 1024 envs × 24 步 rollout、种子 1、`--device cuda`、`sagittal_augmentation = false`。关掉镜像增广是硬约束而非选择：[train.py](../../src/go2_stride/genesis/train.py) 第 142 行要求增广只对 MLP 或 GRU actor 成立，窗口与 SSM 臂无法使用，为保持三臂条件一致只能三臂全关。

超出配方的运行时事实：本机 `uv.lock` 锁的 torch 是 CPU 版本，实验前在项目 `.venv` 装了 `torch==2.14.1+cu130`；Genesis 1.5.0。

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
  uv run --locked python tools/eval_acceptance.py $D/$arm-cont/policy-$ck.pt \
    $D/$arm-cont/eval/cum-$ck --split dev --no-video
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

开发集 21 项验收（含 4 项补充场景）与 17 项核心子集，配对检查点累计 1200/1800/2400：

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

按预注册判据，本轮**不采用**滚动状态：没有任何一臂同时满足"开发集/诊断不退化"与"多轴变速 RMSE 或外力扰动通过率有可复现改善"。`window` 在三个检查点上都不优于 `none`，`ssm` 在累计 2400 上小幅领先（5/17 对 3/17）但同一臂在 1800 落后，且两臂的 `speed-change` vx RMSE 差异（0.435 对 0.419）小于同一臂相邻检查点的波动，不构成可复现收益。

更需要如实说明的是**地板效应**：三臂在累计 2400 步、单阶段配方下都停在"能站能慢走、过不了台阶与多轴变速"的低能力区，核心通过数 0–6 项，与同配方已验证底座的 10/17 不可比。此区间内验收套件的分辨力主要被训练噪声占据，因此本轮结果只能支持"在该配方与该预算下，滚动状态没有带来可测量的改善"，不能支持"滚动状态在机制上无益"。

低位的成因有两条，都已在配方里留下痕迹：一是单阶段 2400 次仍低于验证底座的两阶段 2800 次且缺少阶段 A 的步态成形；二是三臂被迫关闭镜像增广，而验收的 `walk-and-trot` 直接检查 `trot/diagonal_trot`，`diagonal_contact` 奖励在配置里是 0.0，对角小跑的左右对称主要靠增广建立。诊断臂 `diag-none-aug`（同一起点、同一预算，仅打开增广）把这两条分开，结论见下节：增广解释了对角小跑子项的失败，但地板本身来自预算。

## 诊断：增广缺失还是预算不足

诊断臂 `diag-none-aug` 与 `none` 臂**同一份起点**（`policy-0600.pt`，`initial_checkpoint_sha256` 同为 `fc50cc22…`）、同一 1024 envs × 24 步 × 1800 次续训、同一 seed 1，唯一差别是 `sagittal_augmentation = true`。它不进判据，只用来把"增广缺失"和"预算不足"这两条成因分开。

| 检查点 | 验收 | 核心 17 | speed-change vx/vy/wz | `walk-and-trot` 失败项 |
| --- | --- | --- | --- | --- |
| 累计 1200 | 0/21 | 0/17 | 0.436/0.210/0.151 | 站立抖动 + `trot/diagonal_trot` |
| 累计 2400 | 2/21 | 1/17 | 0.456/0.195/0.124 | `walk/vx_rmse`、`trot/vy_rmse`（**`diagonal_trot` 已通过**） |

对照 `none`（无增广）累计 2400：5/21、3/17、0.419/0.187/0.089，`walk-and-trot` 失败项含 `trot/diagonal_trot`。

**读法**：增广确实建立了对角小跑的步态对称——累计 2400 时 `diagonal_trot` 由失败转为通过——但它同时把速度跟踪压低（末次 reward 1.877 对 2.211，speed-change vx RMSE 0.456 对 0.419，核心通过 1/17 对 3/17）。也就是说，增广改变的是"先满足哪一个子项"，并没有把任何一臂抬出低能力区。**地板效应的主因是预算，不是增广**：三臂与诊断臂在累计 2400、单阶段配方下都还停在站立与慢走之间。

这条同时说明本轮的 `diagonal_trot` 失败可以直接归因到配方（窗口/SSM 无法开增广），而不是滚动状态本身的性质；如果将来要让三臂在同一增广条件下比较，需要先让反射路径支持这些 actor，这已作为后续问题登记。

## 后续问题

- 窗口臂的反射增广在实现上是可做的：`WindowActor.forward` 只是把 `(history_size-1, actor_size)` 的缓冲与当前观测拼起来展平，`Go2SagittalReflection.actor` 逐行作用于最后一维，初始缓冲为零，因此镜像样本与原样本走同一网络即可。真正要改的是 [train.py](../../src/go2_stride/genesis/train.py) 第 142 行的限制与对应的校验/测试。
- SSM 臂的状态是 64 维学到的隐状态，不是观测特征的置换，无法由反射精确导出，因此对 SSM 只存在"同预算但不带增广"这一种对照方式，本轮就是这个形式。
- 若要把三臂推进到与验证底座可比的能力区，需要照 [#556](https://github.com/Mtrya/go2-stride/issues/556) 的两阶段配方（阶段 A 步态成形 1000 次 + 阶段 B 1800 次）逐臂重跑，而不是把单阶段预算继续拉长。

## 复跑

```bash
git checkout exp/570-exploration1-streaming-state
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
