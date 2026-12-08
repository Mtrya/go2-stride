# 多轴地形课程中的无状态、滑窗与 GRU 控制

#357 检查控制指令扩展到变速、横移和转向后，相同本体观测下的滑窗与 GRU 能否保留正常步态与停车响应，以及有没有值得用第二训练种子复核的抗扰或地形收益。先前单速配方的台阶收益随种子改变，清空 GRU 状态只确定历史会改变动作。 [两种子单速对照](streaming-state-control.md) · [GRU 隐状态干预](gru-retained-state-disturbance.md)

## 训练与评估

基线是 #351 在同一台 Colab Tesla T4 上从零训练的 45 维本体 MLP。同机训练 8 帧滑窗与 96 维 GRU，Actor 各约 5.2–5.4 万参数，统一训练时 Critic（60 维输入，256／128／64 层宽）、观测归一化、关节控制、指令分布和最高 80 mm 的地形课程。每组使用种子 1、1,024 环境、24 步展开和 300 次更新，各 7,372,800 条转移。训练期间读取累积的指令类别和地形级别以核对实际接触到的条件。 [复用基线的训练配置、权重与日志](https://github.com/Mtrya/go2-stride/releases/tag/encoded-forward-probe-80mm-t4)

| Actor | 参数量 | 每个时刻保留的状态 | PPO 每 epoch 小批次 |
| --- | ---: | --- | --- |
| MLP | 53,708 | 无 | 12 批，每批 2,048 个单步样本 |
| 滑窗 | 53,908 | 7 帧观测，拼入当前帧 | 11 批各 86 条序列，尾批 78 条 |
| GRU | 51,660 | 96 维隐状态 | 11 批各 86 条序列，尾批 78 条 |

有历史模型每个序列长 24 步，使用采样时记录的起始状态。序列中遇到终止或时限截断时重置 Actor，保持训练和部署的时间步语义。Ni 等的实验说明循环基线对架构和优化设置敏感；本轮固定现有截断与重置实现，只比较同预算的三类 Actor。滑窗可在 TOML 的 `[policy]` 下指定 `window_hidden_sizes`。本轮为 `112／96／24`，用实际训练入口确认该宽度能从随机权重初始化且能续训。 [Ni 等](https://proceedings.mlr.press/v162/ni22a.html) · [Pleines 等，§3.1](https://arxiv.org/html/2205.11104v1#S3.SS1)

每种 Actor 的第 150／300 次检查点均按预登记规程回放平地六个带方向的单轴指令、起停、变速与三轴组合。持续前进资格要求 2–7 s 内四足各至少两次完整摆动、纵向误差中位数 ≤0.15 m/s 且整段无摔倒。第 300 次另跑 8° 坡、25／45 mm 台阶及 30／55 mm 障碍，按开发规程判路线和清障。±25 N、0.20 s 的横向推力作用于恒 +0.50 m/s 前进的第 3.00 s，峰值侧移相对于每个 Actor 自己的无扰回放。恢复要求横向速度差在 0.10 m/s 内连续保持 0.50 s。延迟在同一台 Intel Xeon 2.00 GHz CPU 的单个 PyTorch 线程上用固定输入，预热 1,000 帧后计时 4,000 帧，包含归一化、逐步状态更新和有界动作。 [预登记姿态与速度判据](https://github.com/Mtrya/go2-stride/issues/357#issuecomment-7447353131)

## 平地结果和采样构成

三组实际纯前进转移占 84.47–84.49%，组合指令约 9.91–10.01%，停步 1.59–1.74%。除前进之外，每个带方向的单轴分别占 0.52–0.86%。第 300 次时，Genesis 累计记录 MLP／滑窗／GRU 完成 85／0／56 次最高级 80 mm 台阶，最高级障碍三组均为零。

| 更新 | Actor | 恒速前进绝对误差中位数（m/s） | 完整摆动 FL／FR／RL／RR | 带方向单轴 | 停步 |
| ---: | --- | ---: | --- | ---: | ---: |
| 150 | MLP | 0.151 | 21／13／13／15 | 0/6 | 6/6 |
| 150 | 滑窗 | 0.237 | 31／31／30／30 | 2/6 | 3/6 |
| 150 | GRU | 0.107 | 20／19／19／19 | 1/6 | 6/6 |
| 300 | MLP | 0.127 | 11／12／12／11 | 1/6 | 6/6 |
| 300 | 滑窗 | 0.126 | 30／30／30／30 | 1/6 | 6/6 |
| 300 | GRU | 0.047 | 20／19／19／19 | 1/6 | 6/6 |

第 150 次只有 GRU 通过持续前进资格；滑窗通过单轴向右横移和右转。第 300 次三组都通过持续前进资格，单轴只通过正前进。变速指令从 +0.30 升到 +0.60 m/s 时，MLP 的速度中位数从 0.351 升到 0.717，GRU 从 0.287 升到 0.754，滑窗两段均约 0.001。三轴组合段的实测向前速度分别为 0.571、−0.001、0.500 m/s，三组在序列结束时均通过停步。

## 地形与横向扰动

| Actor | 通过的开发地形 | 峰值侧移 −25／+25 N（mm） | 撤力后恢复 −25／+25 N（s） | 单步耗时中位数／P95（µs） |
| --- | --- | ---: | --- | ---: |
| MLP | 8° 坡、25 mm 台阶 | 196.4／44.8 | 超时／0.06 | 80.0／144.2 |
| 滑窗 | 0/5 | 175.7／140.5 | 0.34／0.18 | 106.9／218.8 |
| GRU | 8° 坡、25／45 mm 台阶 | 95.7／62.0 | 0.20／0.18 | 102.7／140.5 |

九条无扰和受推回放均跑满且未摔倒，各有推分支施力前与自己的无扰分支完全一致。MLP 在 +25 N 下峰值侧移最小，GRU 在 −25 N 下最小且能在两种方向恢复。GRU 在 45 mm 台阶于 7.68 s 四足清障；55 mm 障碍于 8.12 s 离开路线侧界、9.08 s 四足清障。五条地形中三组均未摔倒，GRU 的障碍回放仍按路线判据记未通过。

前进占主导的同种子配方下，GRU 的恒速跟踪与 45 mm 台阶表现值得继续验证。三种 Actor 的单轴通过范围都局限在前进，当前结果可用于判断固定前进、部分地形和侧推响应。要比较全向控制中的收益，先提高训练中的带方向单轴和模式切换暴露，再用多个种子保持同一资格判据。 [检查点、训练日志、原始轨迹和独立复算](https://github.com/Mtrya/go2-stride/releases/tag/multiaxis-history-t4)

## 滑窗变速诊断

第 300 次滑窗权重在预登记变速序列中，从 +0.30 m/s 升到 +0.60 m/s 后仍近乎静止。另做四条平地回放。每条先静止 1 s，再给 2 s 的 0 或 +0.50 m/s，最后给 3 s 的 +0.30 或 +0.60 m/s。最后 1 s 的纵向速度中位数如下。四条均未摔倒。

| 前段指令（m/s） | 后段 +0.30 m/s | 后段 +0.60 m/s |
| ---: | ---: | ---: |
| 0.00 | 0.0004 m/s | 0.652 m/s |
| +0.50 | 0.555 m/s | 0.655 m/s |

进一步沿用标准变速序列的 3.00 s 切换点，把后段 +0.60 m/s 保持到 6 s。两条回放前 150 个机身和足端采样、上一动作及干预前滑窗完全一致。一条清空七帧历史一次，从下一拍起照常滚动。两条首步有界动作的 RMS 差为 0.468。清空后的速度先在 3.06 s 短暂降到 −0.154 m/s，最后 1 s 速度中位数为 0.654 m/s。保留历史的分支最后 1 s 为 0.0004 m/s，两条均未摔倒。该测试定位了当前权重对过往观测的敏感性，证据范围是这一次变速和清空时刻。 [干预速度曲线及指令](https://github.com/Mtrya/go2-stride/releases/download/multiaxis-history-t4/window-state-switch.png)

## 复跑

从本轮发布解出 `training.tar.gz`、`evaluation.tar.gz` 到新目录 `run`，并下载 `audit.py` 到同一处。从 #351 的 `evidence.tar.gz` 取得基线目录 `baseline/blind/training`。根目录使用实际训练提交 `40518ee` 和锁定依赖。 [训练源码](https://github.com/Mtrya/go2-stride/commit/40518eee76181b81f586187c32660e77e4798f2e) · [基线发布](https://github.com/Mtrya/go2-stride/releases/tag/encoded-forward-probe-80mm-t4)

```bash
for arm in window gru; do
  uv run --locked --extra genesis go2-genesis-train --device cuda --config "$run/$arm.toml" --output "$run/retrained/$arm"
done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/src:$PWD/tools" \
  uv run --locked python "$run/evaluate.py" "$baseline/blind/training" "$run" "$run/rerun"
python "$run/audit.py" "$baseline/blind/training" "$run" "$run/evaluation"
```

## 新版开发规程的独立回放

[#378](https://github.com/Mtrya/go2-stride/issues/378) 使用既有三份第 300 次权重，在 [MuJoCo 4.1.0 新版套件](https://github.com/Mtrya/go2-stride/commit/e40e6345ed90bc9a4656a125f5ac79f63478e23e) 复核初始静止、横移后停、转向后停、六向组合、持续起伏和起伏地面侧推。三份权重分别来自[本体 MLP 基线](https://github.com/Mtrya/go2-stride/releases/tag/encoded-forward-probe-80mm-t4)的 `blind/training/policy-0300.pt`，以及[同预算滑窗与 GRU](https://github.com/Mtrya/go2-stride/releases/tag/multiaxis-history-t4)的 `window/training/policy-0300.pt` 和 `gru/training/policy-0300.pt`。使用原 checkpoint 的速度范围与原生 Actor，开发地形种子为 4919。

```bash
for actor in mlp window gru; do
  uv run --locked python tools/eval_acceptance.py "$actor.pt" "$actor-dev" --split dev --case stand --case stop-after-lateral --case stop-after-yaw --case six-directions --case rough --case push-left --no-video
done
```

同一权重先按相同起伏路线复跑一次无推力对照，与 35 N、0.16 s 侧推的等时轨迹配对。施力前两条轨迹的已记录机身位置和速度都逐步相同。峰值侧移为相对无推力分支的最大世界 Y 偏差。恢复时间从撤力起算，要求相对无推力分支的横向速度差进入 0.10 m/s 范围并连续保持 0.50 s。

无推力分支使用同一个 `push-left` 用例，仅把推力设为 `None`。以任一 Actor 权重为例。

```bash
PYTHONPATH=tools uv run --locked python - mlp.pt mlp-zero/push-left <<'PYTHON'
from dataclasses import replace
from pathlib import Path
import sys

from eval_acceptance import cases, evaluate_case
from go2_stride.mujoco.policy import load_mujoco_policy

policy, control = load_mujoco_policy(Path(sys.argv[1]))
case = replace(cases("dev")["push-left"], push=None)
evaluate_case(case, policy, control, Path(sys.argv[2]), "dev", video=False, flat_forward_height=False)
PYTHON
```


| Actor | 初始静止四足同时着地 | 起伏路线 | 侧推路线 | 侧推后峰值相对侧移（m） | 横速恢复（s） |
| --- | ---: | --- | --- | ---: | ---: |
| MLP | 0% | 到终点 | 到终点 | 0.180 | 1.14 |
| 滑窗 | 100% | 未到终点 | 到终点 | 0.354 | 3.10 |
| GRU | 100% | 未到终点 | 未到终点 | 0.368 | 0.06 |

滑窗与 GRU 通过初始静止，MLP 全程都没有同时四足着地。三个 Actor 的横移、转向和六向组合用例均未整体通过。GRU 的横速恢复最快，侧移峰值也最大，受到侧推后的机身末位置为 x = 1.34 m。对照分支走到了终点。MLP 的侧移峰值最小，起伏和侧推都到达终点，但两种路线的完整判定仍因停步失败。滑窗只有侧推分支到达终点，其配对轨迹也需要同时保留。

GRU 在这组固定权重、固定开发几何上取得的是首次横速恢复优势。累计侧移、通过性和多向能力分别有其他排序。下一轮结构比较应先保证训练样本有足够的非前进指令，并同时报告三项扰动指标。这也与 [Motion Mamba 2.0](https://arxiv.org/html/2611.29897#S4.SS4) 的启发边界一致。其历史状态按已接受动作窗口更新，另由低层控制器跟踪生成的动作。Go2 对照用的是同一个控制步里的直接动作推理。 [两条推力分支、完整输出及统计](https://github.com/Mtrya/go2-stride/releases/tag/go2-streaming-rough-replay)

## GRU 状态清空时机

以 #378 发布的冻结 GRU 权重和开发起伏地形复跑。施力从 2.30 至 2.46 s，比较保留历史、施力开始时清空一次、撤力时清空一次、撤力后 160 ms 清空一次。每种处理都执行 −35 N、+35 N 与对应的无推力对照。清空只改变 Actor 的递推状态，仿真状态、上一动作和当前指令沿用原控制循环。这个干预把论文中持续保留状态的设计线索转成一个 Go2 可检验问题，观察状态效应是否随扰动方向和干预时机而改变。[Motion Mamba 2.0 §IV-D](https://arxiv.org/html/2611.29897#S4.SS4)

MuJoCo 4.1.0 WASM CPU 的 12 条回放均完成 515 步且未摔倒。每条清空支在干预前与同推力保留支逐行一致。峰值侧移取全程相对各自无推力对照的世界坐标 Y 偏差；横速恢复沿用 0.10 m/s、连续 0.50 s 判据。表内每格按「峰值侧移 / 横速恢复 / 界内到达」记录。

| 状态处理 | −35 N | +35 N |
| --- | --- | --- |
| 保留 | 0.427 m / 0.44 s / 未到达 | 0.486 m / 0.06 s / 未到达 |
| 施力开始 | 0.113 m / 1.78 s / 7.38 s | 0.450 m / 0.12 s / 未到达 |
| 撤力时 | 0.644 m / 2.64 s / 未到达 | 0.200 m / 0.06 s / 6.82 s |
| 撤力后 160 ms | 0.123 m / 5.08 s / 7.10 s | 0.342 m / 0.06 s / 未到达 |

−35 N 分支说明首次横速恢复快和最终到达可以分离。+35 N 只有撤力时清空的分支到达。无推力分支的到达时间也随清空时机发生变化，从 6.78 到 7.52 s，因此每个时机使用同处理的独立无推基线。结果限定在这一份权重和同一开发场景，支持在后续多种子训练比较中同时保留方向、恢复时间和到达率。[12 条轨迹与复算脚本](https://github.com/Mtrya/go2-stride/releases/tag/go2-gru-state-reset-timing)
