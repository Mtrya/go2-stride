# 纯本体策略的静止、速度和地形课程

[#370](https://github.com/Mtrya/go2-stride/issues/370) 训练单一本体 Actor。本次先检验同一份权重能否在平地真静止、按高度目标蹲起并跟踪 0.4／0.9 m/s，再决定是否扩到 2.0 m/s。地形课程与这些能力同步训练，所有回放仅使用开发集。

## 首轮配置和复跑

[源码及配方](https://github.com/Mtrya/go2-stride/tree/687ea03baac612991c87f96f2108122a7588b5d4) 从随机初始化训练 300 次。Colab Tesla T4、Genesis 1.5.0、PyTorch 2.15.0+cu132，种子 1，每次 1,024 个环境 × 24 步，共 7,372,800 条转移。训练用前进速度上限为 1.10 m/s，检查点接口上限为 2.0 m/s。本轮保留 50、100、150、200、250 和 300 次权重。 [配置、训练日志、全部权重、开发集轨迹和录像](https://github.com/Mtrya/go2-stride/releases/tag/go2-proprioceptive-first-stage)

```bash
uv run --locked --extra genesis go2-genesis-train --device cuda --config configs/full-speed-proprioceptive.toml --output proprioception-run
```

从 [MuJoCo 验收代码](https://github.com/Mtrya/go2-stride/commit/e40e6345ed90bc9a4656a125f5ac79f63478e23e) 复跑只需检查点。第 300 次权重 SHA-256 为 `e86b9e1f1780665d69d60f7c95457ab77f90f1f81fa7aa99e06fe18b10c58add`。

```bash
uv run --locked python tools/eval_acceptance.py proprioception-run/policy-0300.pt proprio-dev --split dev --no-video
```

## 首轮结果

| PPO 更新 | 静止末段水平速度 RMS（m/s） | 四足同时着地 | 0.4 m/s 前向 RMSE（m/s） | 0.9 m/s 前向 RMSE（m/s） |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 0.0131 | 100% | 0.400 | 0.900 |
| 100 | 0.0009 | 100% | 0.400 | 0.900 |
| 150 | 0.1758 | 80% | 0.398 | 0.099 |
| 200 | 0.0003 | 100% | 0.172 | 0.077 |
| 250 | 0.0010 | 100% | 0.119 | 0.071 |
| 300 | 0.0013 | 100% | 0.121 | 0.080 |

第 300 次权重从静止出发和中速运动后均稳定四足着地。平地走速跟踪达到速度判据，0.9 m/s 段主要以前后足成对交替，两组独占对角支撑均为零。将起始关节姿态按两个对角组加入 ±0.01／±0.03 rad 小扰动后，五条回放各取后 150 帧，均为双前支撑 52 帧、双后支撑 85 帧，仍无独占对角支撑。 [平地录像](https://github.com/Mtrya/go2-stride/releases/download/go2-proprioceptive-first-stage/walk-and-trot.mp4)

蹲下高度 RMSE 为 28 mm，随后原地起立误差为 61 mm。低姿行走几乎停在原处，六向与组合命令也存在明显缺口。Genesis 在末轮累计已有坡面、起伏地形和块状地形进阶，台阶和离散障碍只记录到最容易一级的通过。MuJoCo 的开发集高台阶、障碍、起伏和块状路线均未通过。综合开发集 1/17，仅初始静止用例整体通过。1.5 与 2.0 m/s 窗的前向速度误差分别为 0.493 与 1.050 m/s。

下一轮沿用这份原生权重扩充前进、横移和转向的采样，并在高度目标变化后重新计时，让起立阶段有时间移动关节。扩训后用同一套开发场景复核真静止、变速、六向、高度跟踪和地形。对角步态仍需用足端接触时序独立判断。
