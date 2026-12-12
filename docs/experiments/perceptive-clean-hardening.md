# 从零训练 3,200 次，站姿更对称，仍在第一阶前停步

[实验 #655](https://github.com/Mtrya/go2-stride/issues/655) 检验从头训练能否同时满足 [#617 的要求](https://github.com/Mtrya/go2-stride/issues/617)。选出的 3200 在平地站得更对称，中高速对角交替清楚，但只保住发布版 0400 已过的 **11/22** 项。默认起步等 0.60 s 再上台阶，它在第一阶前停住。取消等待会碰到台阶，随即跌倒。保留 0400 演示，3200 只作研究对照。

[四地形并排录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-clean-hardening-cruise.mp4) · [蹲起与一挡前脚近景](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-clean-hardening-posture.mp4) · [变速与停步三视角](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-clean-hardening-gait.mp4) · [3200 权重](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-clean-hardening-3200.pt) · [完整记录](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-clean-hardening.tar.gz)

## 选择看哪份权重

此前多轮短续训在保留旧路线和拓宽速度之间反复取舍，见[方向讨论](https://github.com/Mtrya/go2-stride/issues/617#issuecomment-7656637398)和[落地对照](foot-landing.md)。本轮从随机参数和空的观测统计开始，发布版只用于对照。[事先约定](https://github.com/Mtrya/go2-stride/issues/655#issuecomment-7656708335)只看下表四个候选，先比较保留数，再比默认三挡、开发总分、站立和再起立中较差的相对角差、更新次数。所有评分使用原始场景，和[后来的演示场景修改](https://github.com/Mtrya/go2-stride/pull/657)分开。

| 更新 | 原有通过项保留 | 常规开发 | 补充通过 | 三挡默认通过的地形 | 站立 / 再起立角差 rad | 极端响应 |
| --- | ---: | ---: | --- | --- | ---: | --- |
| 发布 0400 | 22/22 | 20/21 | 下台阶、冲刺停步 | 台阶、连续起伏 | 0.729 / 0.796 | 未过 |
| 1600 | 2/22 | 2/21 | 无 | 无 | 0.104 / 0.055 | 过 |
| 2000 | 5/22 | 5/21 | 无 | 碎块 | 0.076 / 0.050 | 过 |
| 2400 | 6/22 | 6/21 | 无 | 连续起伏 | 0.142 / 0.114 | 未过 |
| 3200 | 11/22 | 10/21 | 冲刺停步 | 障碍 | 0.034 / 0.009 | 过 |

保留数的分母是 0400 通过的 20 个常规项加两项补充。3200 失去转向后停步、蹲起行走、坡面、楼梯、两种高度场、前向推扰、高低摩擦、地形直通和下台阶。常规项无新增跌倒。极端项单列，3200 在满杆维持了 150 步，相对零指令的前 10 步力矩差 RMS 为 7.73 N·m，平地分支前 30 步的纵向、横向和偏航响应差分别为 1.455 m/s、0.128 m/s 和 1.240 rad/s，未摔倒。1600 在 2.92 s 摔倒，极端响应仍过，说明这一项只检验操作者意图。

只有 3200 进入扩展开发测试。它满足站立和再起立末秒四足全接触、两次角差各缩小至少 25%、极端响应及常规无新增跌倒。保留数未达 20/22，默认三挡 **1/4**、四种等待 **2/16**、五档直行 **5/20**，也都低于 4/4、14/16、17/20 的门槛。按约定未开预留集，未送独立 25 场景压测。详见 `evaluation/selection.json` 和 `evaluation/comparison.json`。

## 台阶前停步和高度场卡住是两个问题

[前三份权重](https://github.com/Mtrya/go2-stride/issues/655#issuecomment-7658601272)在平地也偏慢。到 3200，平地有所恢复，上台阶的接近段仍几乎不动。下表速度是各段**后半段**机身前向均速，末列取整条台阶路线，台阶和四地形直行均为 rough-development 种子 4919。`evaluation/approach.csv` 同时列出整段均速、计分帧数、RMSE 和首次触及地形时间。

| 版本 | 平走 0.40 | 低姿 0.40 | 台阶接近 0.45 | 全程最大 x / 首触 |
| --- | ---: | ---: | ---: | --- |
| 发布 0400 | 0.392 | 0.332 | 0.551 | 4.836 m / 1.052 s |
| 1600 | 0.232 | 0.000 | 0.001 | 0.229 m / 未触 |
| 2000 | 0.153 | 0.002 | −0.001 | 0.201 m / 未触 |
| 2400 | 0.181 | 0.007 | −0.013 | 0.316 m / 未触 |
| 3200 | 0.326 | 0.177 | −0.008 | 0.319 m / 未触 |

前三列速度单位为 m/s。低姿目标 0.22 m，3200 边走边起立后增至 0.317 m/s。下楼补测从平台静止开始，0.34 m/s 指令持续 7 s，后半段四脚各有 100% 支撑，前向 RMSE 为 0.340 m/s。上下行都未完成路线。

[直行录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-clean-hardening-cruise.mp4)的第一组把楼梯和障碍放在一起。相同三挡下，3200 在台阶前约 x = 0.28 m 停下，却能直穿六块障碍。0400 在障碍终点前先出界，随后前进仍记失败。下表固定等待 0.60 s 后直行 8 s，最右列只用三挡，包含全部四次等待。两组共用默认三挡那一条。

| 地形 | 0.75 | 0.90 | 1.00 | 1.10 | 1.20 m/s | 1.00 m/s 通过的等待 |
| --- | --- | --- | --- | --- | --- | --- |
| 台阶 | 未触 | 未触 | 未触 | 未触 | 未触 | 无 |
| 障碍 | 过 | 过 | 过 | 跌倒 | 跌倒 | 0.60、3.00 s |
| 连续起伏 | 未到 | 未到 | 未到 | 过 | 未到 | 无 |
| 碎块 | 未到 | 过 | 未到 | 未到 | 未到 | 无 |

- 台阶五档最大 x 只有 0.223–0.340 m，末秒净位移绝对值均小于 0.4 mm。三挡等待 2 s 或 3 s 也未触阶。立即起步时左前脚在 0.676 s 触到第一阶，0.70 s 跌倒。障碍立即起步也在 0.82 s 跌倒。这两次属于扩展直行，未混入常规跌倒统计。
- 两种高度场的五档失败共八条，末段都出现同足近水平反向接触。另按开发与起步目录抽查 15 条回放（含重叠的三挡条件），逐帧对齐 7,735 步，12 条在最后 50 步每步均检出。每 20 ms 只取最后一个 2 ms 求解步，要求同足两接触法向力各 ≥10 kN、法向垂直分量绝对值 ≤0.1、两法向点积 ≤−0.99。短暂反向接触也能出现在成功轨迹上。见 [#639](https://github.com/Mtrya/go2-stride/issues/639)、`evaluation/3200/{contacts,stair-contacts}.json` 和 `speed-panel/clean/contact-audit.json`。这个现象解释不了尚未碰到台阶就停下的轨迹。
- 同场景五档合计，发布版、宽速度 0800、[运动参考 0700](https://github.com/Mtrya/go2-stride/issues/647)、本次 3200 各过 12、15、18、5 条。每格一次固定回放，不能当成独立随机试验估算成功概率。

## 前后腿对称了，前脚在慢走时仍然滑

[蹲起录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-clean-hardening-posture.mp4)从左上顺时针依次为 0400、0800、3200、0700。第一段三个目标高度各保持 3 s，比较每段末秒的前后两组小腿关节均角之差的绝对值。3200 站立前后均角为 −1.586 / −1.620 rad，0400 为 −1.254 / −1.983 rad。前腿弯得更多、后腿伸得更直，两者共同缩小了角差。3200 的站立、蹲下、再起立实高 305、184、305 mm，目标 315、200、315 mm，三个末秒四脚均全程接触。站立与再起立角差分别缩小 95.3% 和 98.8%，两组小腿仍比名义姿态 −1.42 rad 弯，蹲下也低于目标。

- 在平地静止或从 1.00 m/s 减速后，分别给 0.20 和 0.35 m/s 指令 4 s，取末两秒。0.20 时两种起步实速分别为 0.002 和约 0 m/s，均无完整摆动。0.35 时实速 0.251 和 0.245 m/s，完整摆动分别为 24 和 23 次，全部来自后腿。一次摆动要求窗口内离地并再次触地，连续离地至少 60 ms。见 [#648](https://github.com/Mtrya/go2-stride/issues/648) 和 `entry/response.csv`。
- 看录像第三段一挡起步。机身在计分窗向前 502 mm。左前和右前脚最高净空仅 4.2 和 5.9 mm，最长连续卸载 28 和 36 ms。逐 2 ms 积分接触点切向速率，载荷大于 10 N 时两脚各滑 179 和 213 mm，改用 20 N 仍有 110 和 105 mm。`entry/slip.csv` 和 `entry/clean` 保留四足接触力、滑速和轨迹。
- [变速录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-clean-hardening-gait.mp4)将三视角与最近一秒的足端接触对齐。每段持续 2 s，给 0.40、0.90、1.50、2.00、2.80 m/s 时末秒实速分别为 0.332、1.017、1.598、2.102、2.920 m/s。3–4 s 两组对角各单独支撑 36% 的时间。9–10 s 腾空占 28%，落地后仍能看到对角交替，11–12 s 已连续四足支撑。高速时支撑足中心位移估计的滑速 P95 达 1.353 m/s。该量按 20 ms 接触帧计算，与前面的载荷筛选积分口径不同。
- 另用 3200 在虚拟显示下向演示窗口送入脚本生成的键盘事件，记录 670 和 290 步，中间重置，回放都未摔倒。第一段低姿目标 0.16 m 时给一挡，后半段实速仅 0.013 m/s，恢复站高后为 0.251 m/s。`keyboard` 保存输入，`live-replay` 保存逐段结果，`paired` 则给四份策略重放相同的旧键盘输入（679、295 步）。这只验证软件输入与回放，未用实体手柄。

## 训练日志能说明什么

[源码 289ec34](https://github.com/Mtrya/go2-stride/commit/289ec34abd13dbf0059c6e49e95c0d21df85de6e) 和[配置](../../configs/perceptive-clean-hardening.toml)固定 160 点前视 CNN、动作缩放 0.85 rad、初始标准差 0.50。PPO 学习率 0.00015，上限 0.00030，Actor 倍率 0.75。全程无初始权重、无教师损失、无触地缓落代价，Actor 与 Critic 归一化都更新。平地纵向范围 −1.0 至 2.8 m/s，横向 ±0.5 m/s，偏航 ±1.5 rad/s。台阶、障碍、起伏、碎块各用 0.35–1.20 m/s 的八个档位，碎块四布局，障碍三布局。最高档台阶 120 mm、障碍 130 mm，轻量 PD 随机化按环境固定，实际 Kp 为 36.002–43.995、Kd 为 0.900–1.100。

[资格检查](https://github.com/Mtrya/go2-stride/issues/655#issuecomment-7656892270)用 416 环境 × 24 步 × 32 次，采集 319,488 步，日志耗时 54.7 s。正式训练另从头启动，seed 1，1,024 环境 × 24 步 × 3,200 次，共 78,643,200 步。Colab T4 训练日志计 8,741.6 s。客户端中途断开，云端同一进程跑完，未从快照续训。每 400 次保留一份权重并比对 SHA-256。含镜像后，最后两个归一化器计数各为 157,286,400。最后 100 次混合指令跟踪 RMSE 分别为 0.347 m/s、0.107 m/s 和 0.243 rad/s，平均每次更新摔倒 2.31 次。

参考 [Rudin 等的地形课程](https://proceedings.mlr.press/v164/rudin22a.html)和[作者实现](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py#L388-L409)，本轮保留逐环境调难度，按路线成败升降一级。同时将 79 个台阶环境中的 39 个、78 个障碍环境中的 39 个固定在最高档，避免只从较矮地形推断高难度表现。下表是 `colab/hardening-formal/training.jsonl` 的 `terrain.crossings` 和 `terrain.failures` 最高档累计计数相减，每格为通过 / 失败的回合数。

| 更新区间 | 台阶 | 障碍 | 连续起伏 | 碎块 |
| --- | ---: | ---: | ---: | ---: |
| 2801–3200 | 660 / 535 | 1329 / 1318 | 3218 / 0 | 2982 / 52 |
| 1–3200 | 4169 / 4074 | 1883 / 10791 | 20988 / 213 | 14187 / 2388 |

障碍在 2401–2800 仅 445 / 1705，最后 400 次有改善，但其中 1.20 m/s 仍只有 77 / 394。台阶计数合并了 69 个上行和 10 个下行环境，不知道这 660 次中有多少成功上楼。训练使用带探索的动作，课程会改变每个难度下的回合数，上行训练只要求机身到达 x = 1.81 m，三挡直行还需离开平台、下楼，到达 x = 4.68 m。不能拿这张表替代固定权重、给定起步方式的 MuJoCo 验收。

[关于从简单课程起跑的建议](https://github.com/Mtrya/go2-stride/issues/655#issuecomment-7658990350)值得实测。核对代码和输入后，有两点关系到怎么区分解释。

1. [名义站姿代价](https://github.com/Mtrya/go2-stride/blob/289ec34abd13dbf0059c6e49e95c0d21df85de6e/src/go2_stride/genesis/env.py#L1073-L1089)要求三轴零指令连续至少 0.24 s、目标为名义高度且高度误差 ≤30 mm。它在有前进指令时不直接计入。扫描噪声从零逐渐增加，100 次更新到全量。高度课程到第 141 次才覆盖最低的 0.16 m。仅凭这次联合配置无法把失败归因于某一项或断定冷启动是唯一原因。
2. [停滞终止](https://github.com/Mtrya/go2-stride/blob/289ec34abd13dbf0059c6e49e95c0d21df85de6e/src/go2_stride/genesis/env.py#L951-L960)要求平面指令模长 ≥0.30 m/s 时平面实速模长连续 125 步低于 0.08 m/s。全程计数为零。它没有测量一段时间内向目标推进的净距离。下一步可先固定同一份 3200，分开上行和下行，配对立即起步与等待起步，区分去掉动作采样、去掉扫描噪声以及换引擎各自对首次接触和登顶的影响，再用来选择课程。

## 复跑

[单独下载 3200](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-clean-hardening-3200.pt) 的 SHA-256 为 `1506b4b152481bf0f8396717416cc84e68e8a6fbc34ce7e2ad7f3799a049d0a5`。试驾用 `uv run --locked go2-demo --checkpoint go2-clean-hardening-3200.pt --terrain stairs --split rough-development`。从 Release 重下这份权重，在含 [#657](https://github.com/Mtrya/go2-stride/pull/657) 的版本追加 `--smoke-steps 150`，平地、坡面、台阶、障碍、连续起伏、碎块各走完 150 个数值有限的控制步。这里仅检查入口，精确对照请用下面的源码版本。

将下列归档解压至同一 `evidence` 目录，保留四个顶层文件夹。第一份提供本次八个快照、日志、键盘输入、轨迹、录像和复跑脚本。其余分别提供 0700、0800 与基准验收、0400 与共用键盘记录。

| 归档 | SHA-256 |
| --- | --- |
| [go2-clean-hardening.tar.gz](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-clean-hardening.tar.gz) | `a62b8db28c9acd2413826176851cdeeeecf67bfa7c73efd8deadd5f91ffb19e1` |
| [go2-crossing-reference.tar.gz](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-crossing-reference.tar.gz) | `53d1e156988e1e9b5305a6f3e47e69feedd14f54d36820eb773f3774e75cb94a` |
| [go2-terrain-hardening.tar.gz](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-terrain-hardening.tar.gz) | `d408954279bf4ccc4163b9355d9719aab5b7b537d9b3156aba8185becbe7e504` |
| [go2-moving-reference.tar.gz](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-moving-reference.tar.gz) | `3f76223161f3fc323c3cbb66e78f0b1675bdd4a40adccb013c07e2940fe98c4d` |

在 [289ec34](https://github.com/Mtrya/go2-stride/commit/289ec34abd13dbf0059c6e49e95c0d21df85de6e) 源码根目录运行，也可将 `evidence/clean-hardening/colab/hardening-source.tar.gz` 解压到空目录用作源码。Linux CPU 复核使用 Python 3.13.11、PyTorch 2.15.0、MuJoCo 4.1.0、NumPy 2.5.5、Pillow 13.0.0。另需 FFmpeg、ffprobe、fontconfig、Noto Sans CJK SC、DejaVu Sans、支持 EGL 的 Mesa 和项目固定的 Go2 模型。

```sh
set -eu
uv sync --locked
uv pip install pillow==13.0.0
bash evidence/clean-hardening/scripts/reproduce.sh evidence replay
```

用新解压的归档重跑，重新选到 3200，脚本核对 39 项记录及 956 份分组 CSV。另查键盘回放和图像后，全部 960 份 CSV、4 段录像和 40 张截图逐字节一致，48 份 NPZ 的 276 个数组逐项相等。逐字节检查只适用于相同运行环境，换平台请先核对权重、场景和第一处轨迹分歧。

重训另在 Colab T4 使用 Python 3.13.18、PyTorch 2.15.0+cu132、Genesis World 1.5.0。本机从原始日志和权重重算两份 `verification.json` 均与云端一致。实际执行的 `{setup,train,collect}-hardening.sh` 都在 `colab` 下。以下两次独立启动，均不加载其他权重。

```sh
set -eu
uv sync --locked --extra genesis
export PYTHONPATH=src:. OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
conf=configs/perceptive-clean-hardening.toml
check=evidence/clean-hardening/colab/verify-training.py
.venv/bin/python -m go2_stride.genesis.train --device cuda --config "$conf" --output qualify --num-envs 416 --iterations 32
.venv/bin/python "$check" qualify
.venv/bin/python -m go2_stride.genesis.train --device cuda --config "$conf" --output formal
.venv/bin/python "$check" formal
```
