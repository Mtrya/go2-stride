# 2D 卷积高程编码 + GRU 递推前视路径的同预算对照

[#430](https://github.com/Mtrya/go2-stride/issues/430) 检验清单第 4 项的架构升级能否从正常入口训练，并且不劣于同预算的 MLP 前视路径。前视高程网格此前经 [48,24] 全连接逐点压缩，新路径改为 8/16/24 通道的二维卷积栈编码 16×10 网格，再接 96 维隐藏状态的 GRU 递推。GRU 的价值在短时遮挡下已有机制层面证据（[递推遮挡记录](recurrent-forward-height-occlusion.md)），本轮回答的是训练层面：新路径在同配方同预算下能否追平 MLP 对照。

判据取三层数字：训练回报曲线、开发集验收套件逐项通过数，以及地形与速度用例的连续指标（机身位移、速度 RMSE、摔倒）。镜像增广（左右镜像样本计入 PPO 更新）要求在新路径上仍成立，以每轮更新的镜像样本数和 [tests/test_genesis_transitions.py](../../tests/test_genesis_transitions.py) 的镜像历史用例为准。

## 运行配置

分支 `feature/gru-sagittal-augmentation` 顶端提交 fbd231f。两份配方 [configs/perceptive-encoder-mlp-dev.toml](../../configs/perceptive-encoder-mlp-dev.toml) 与 [configs/perceptive-encoder-cnn-gru-dev.toml](../../configs/perceptive-encoder-cnn-gru-dev.toml) 仅 `[policy]` 段不同：MLP 臂用 `forward_height_encoder = "mlp"`、编码器宽度 [48,24]；CNN-GRU 臂用 `forward_height_encoder = "cnn"`、通道 [8,16,24]，加 `actor_history = "gru"`、`history_size = 96`。其余逐项对齐：360 envs × 24 步 × 500 次更新、种子 1、粗地形开发课程（`rough-development`，台阶至 120 mm、障碍至 130 mm）、指令范围至 2.0 m/s。Genesis 1.5.0、Tesla T4（Colab）。先各跑 20 envs × 8 步 × 2 次更新的冒烟并过站立用例，再全预算训练，第 100/300/500 次检查点在开发集（种子 4919）跑完整验收套件。

```bash
uv run --locked --extra genesis go2-genesis-train --device cuda \
  --config configs/perceptive-encoder-cnn-gru-dev.toml --output runs/430-cnn-gru
uv run --locked python tools/eval_acceptance.py runs/430-cnn-gru/policy-0500.pt \
  runs/430-cnn-gru-dev-0500 --split dev --no-video
```

MLP 臂把配置与输出名换成 mlp。两臂的冒烟站立回放都通过。 [权重、训练曲线与逐项汇总](https://github.com/Mtrya/go2-stride/releases/tag/go2-430-cnn-gru-vs-mlp)

## 结果

训练回报（mean_reward，种子 1）：

| 更新 | 1 | 100 | 200 | 300 | 400 | 500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mlp | 1.017 | 1.474 | 1.654 | 1.689 | 1.813 | 1.868 |
| cnn-gru | 0.965 | 1.561 | 1.685 | 1.630 | 1.704 | 1.751 |

开发集验收套件 19 用例中，两臂各检查点都只通过站立（stand），其余 18 项全失败；cnn-gru 第 100 次连站立也未过。两臂 500 次时 walk／trot 段的水平速度 RMSE 分别为 0.398／0.896 与 0.395／0.900 m/s，移动相位上足面触地占比恒为 1.0——即两臂在此预算下都还是站立策略。

地形用例上两臂同样基本原地：13.9 s 内机身位移 0.07–0.40 m，无摔倒。mlp 第 500 次开始出现分化：在起伏、碎石、坡面与两种摩擦变体上位移 1.09–1.25 m，但在台阶上 1.16 s 摔倒、在障碍上 0.72 s 摔倒；cnn-gru 第 500 次在所有地形用例保持直立，位移 0.19–0.40 m。镜像增广两臂每轮更新计入 8,640 个镜像样本（360 envs × 24 步），GRU 臂以镜像初始隐藏状态配合镜像历史，PPO 更新按 Mittal 等的反射样本法重赋似然与优势。

## 结论

同预算下 CNN-GRU 路径可从正常入口训练且不劣于 MLP 对照：开发集逐项结果两臂完全同级（1/19，均仅站立），训练回报曲线 500 次时 1.751 对 1.868，差距 6%，两条曲线都仍在上升。验收条目“不劣于同预算 MLP”在此预算下按逐项平级成立。

这一预算同时说明两臂都远未学会该配方的运动任务：粗地形课程加 2.0 m/s 指令范围在 500 次更新内只训出站立策略，速度跟踪与地形前进均未展开。因此本轮能回答的仅是“新路径训练不劣”，架构的感知收益（卷积利用 2D 结构、GRU 在遮挡中保留地形信息）需要更长联合训练和遮挡条件才能体现——联合训练归 [#409](https://github.com/Mtrya/go2-stride/issues/409)／[#371](https://github.com/Mtrya/go2-stride/issues/371)，GRU 携带信息的机制证据见 [#368](https://github.com/Mtrya/go2-stride/issues/368)。mlp 第 500 次在台阶与障碍上的摔倒与 cnn-gru 的全程直立是单种子现象，不作为架构优劣的证据，留给更长预算下的复验。

## 复跑

```bash
git checkout fbd231f
uv sync --locked --extra genesis
uv run --locked --extra genesis go2-genesis-train --device cuda \
  --config configs/perceptive-encoder-mlp-dev.toml --output runs/430-mlp
uv run --locked --extra genesis go2-genesis-train --device cuda \
  --config configs/perceptive-encoder-cnn-gru-dev.toml --output runs/430-cnn-gru
for arm in mlp cnn-gru; do for ck in 0100 0300 0500; do
  uv run --locked python tools/eval_acceptance.py runs/430-$arm/policy-$ck.pt \
    runs/430-$arm-dev-$ck --split dev --no-video
done; done
```

训练约 30 分钟/臂（T4 实测 6.3–7.0k FPS），评测约 4 分钟/检查点。逐项对照数字从各 `summary.json` 的 `results` 读取，机身位移在 `rollout.distance_xy_m`，速度 RMSE 在 `phases[*].metrics.velocity_rmse`。
