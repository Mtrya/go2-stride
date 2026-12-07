# 前视策略的全指令课程与接触前对照

[#371](https://github.com/Mtrya/go2-stride/issues/371) 使用独立高程编码器，从随机初始化在与 [#370](full-speed-proprioceptive.md) 相同的开发课程、奖励、指令分布及 PPO 预算下训练。本文记录前视和纯本体的配对训练，以及同一前视权重遇到真实与遮蔽输入时的闭环对照。

## 首轮配置

[源码和配置](https://github.com/Mtrya/go2-stride/tree/e0e5fca) 用 Colab Tesla T4、Genesis 1.5.0、PyTorch 2.15.0+cu132 和种子 1 训练 300 次，1,024 个环境 × 24 步，共 7,372,800 条转移。以机身航向为坐标在前方 0.12–0.96 m、左右 ±0.28 m 查询 7×5 高度网格，经过 48／24 维独立编码器，拼接到 46 维本体帧后交给 MLP Actor。相比此前 [80 mm 试验](encoded-probe-training-80mm.md)，网格向前延长，以保留高速段可见时间。独立压缩设计参考 [Miki 等的高程分支](https://arxiv.org/html/2201.08117#S4)。

在 [MuJoCo 4.1.0 的新版规程](https://github.com/Mtrya/go2-stride/commit/e40e6345ed90bc9a4656a125f5ac79f63478e23e) 回放第 300 次权重。第 300 次 SHA-256 为 `2f5ae5019217acf48fe607e7b2a6d89d23c8a40f6d6cb59d9f84f152e6d0a221`。两个分支使用同份权重、相同站姿、指令和碰撞地形。遮蔽分支把每个探针替换为机身脚下平地读数。取两支中较早首次接触前的共同采样帧，比较前足相对机身的世界 X 和 Z 坐标。 [配置、训练、权重和回放](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-first-stage)

```bash
uv run --locked --extra genesis go2-genesis-train --device cuda --config configs/full-speed-perceptive.toml --output perception-run
uv run --locked python tools/eval_acceptance.py perception-run/policy-0300.pt preview-dev --split dev --no-video
uv run --locked python tools/eval_acceptance.py perception-run/policy-0300.pt preview-flat --split dev --case stairs --case obstacles --case rough --case rubble --flat-forward-height --no-video
```

## 首轮结果

| 开发场景 | 真实／遮蔽首次接触（s） | 首触前最大前足 X／Z 差（mm） | 到终点，真实／遮蔽／纯本体 | 摔倒，真实／遮蔽／纯本体 |
| --- | ---: | ---: | --- | --- |
| 120 mm 台阶 | 1.430／1.194 | 108.4／94.5 | 否／否／否 | 否／是／是 |
| 离散障碍 | 0.828／1.052 | 62.7／37.2 | 否／否／否 | 否／否／是 |
| 连续起伏 | 1.178／1.270 | 33.3／45.8 | 是／否／否 | 否／否／否 |
| 块状地形 | 1.150／1.286 | 47.4／59.7 | 否／否／否 | 否／否／否 |

真实前视在连续起伏路线抵达终点，末位置 x = 5.23 m。遮蔽分支的末位置为 2.89 m。该证据支持这份权重在此固定路线用前视改善了通过性，同时套件仍记录右斜行和末段前进跟踪失败。四条路线都出现可测的接触前足端差异，差值含摆动时序与位置共同变化。高台阶和高障碍本轮都未清障。第 200 次权重在同样的真实输入台阶路线未发生首次接触，说明新增视野本身也可能改变是否接近障碍。

平地初始真静止通过，四足着地 100%。0.9 m/s 前向 RMSE 为 0.120 m/s，两组独占对角支撑为 34.7%／32.0%，而匹配纯本体均为 0%。前视组的 0.4 m/s 跟踪未达标。原地起立高度 RMSE 为 3.2 mm，蹲下误差为 92.9 mm。开发集整套 1/17，两套策略仍需提高多轴跟踪、高速和高难地形表现。

下一阶段与纯本体使用相同的扩速、多轴采样和蹲起计时配方。所有运行仍在开发集评估，预留集留待候选冻结。

## 扩速与多轴命令

[扩训源码及配方](https://github.com/Mtrya/go2-stride/tree/746ee35adb30afc7e71b7dbec1f2a6a429886b11) 从首轮第 300 次权重初始化，用同一 Colab T4 执行 400 次更新，共 9,830,400 条转移。纯前进占 51.4%，纯后退占 2.7%。 [八份检查点、运行日志和本机验收](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-expanded-run)

| 扩训更新 | 初始静止 | 0.9 m/s 前向 RMSE | 2.0 m/s 前向 RMSE | 原地蹲下／起立高度 RMSE | 起伏路终点，真实／遮蔽 |
| ---: | --- | ---: | ---: | ---: | --- |
| 150 | 通过 | 0.081 m/s | 0.778 m/s | 65／11 mm | 否／未测 |
| 250 | 未过，五次抬脚 | 0.164 m/s | 0.589 m/s | 36／15 mm | 是／是 |
| 300 | 未过 | 0.219 m/s | 0.474 m/s | 28／32 mm | 否／未测 |
| 350 | 通过 | 0.235 m/s | 0.436 m/s | 45／15 mm | 是／否 |
| 400 | 通过 | 0.219 m/s | 0.455 m/s | 20／25 mm | 否／是 |

第 400 次检查点通过 2/17 个完整开发用例（初始静止、转向后停止）。1.5 和 2.0 m/s 窗内速度 RMSE 为 0.088 和 0.455 m/s，均满足对应分段判据。2.0 m/s 窗末半段前向中位速度为 1.552 m/s。0.9 m/s 窗两组独占对角支撑为 46%／52%。低速 0.4 m/s 窗的 RMSE 为 0.251 m/s，快速运动后停止仍有重复抬脚。独立起步的 −0.75 m/s 后退中位速度仍接近零，±0.35 m/s 横移可起步并伴随约 0.11–0.14 m/s 的前漂。

开发起伏路上，真实探针在第 350 次的末位置为 5.68 m，遮蔽后为 5.05 m。第 400 次的真实／遮蔽末位置分别为 1.23／6.12 m，两支均未摔倒；前视在这条路线上的通过收益随检查点改变，第 400 次有真实探针时反而未抵达。该权重的高台阶两支均摔倒，离散障碍均未完成清障。 [独立的 105–150 mm 障碍首触前复核](https://github.com/Mtrya/go2-stride/blob/main/docs/experiments/pre-contact-gait-adjustment.md#105150-mm-高障碍复核)

下一轮从第 400 次权重开展同配方的方向采样扩训，保留首轮独立高程编码。纯本体的首次 50 次方向更新已减小横移前漂，后退仍近零。前视支在同样暴露下检查横移串轴和后退，同时复查原地静止、跑速和机身高度窗口。

## 方向采样扩训

[方向采样配方](https://github.com/Mtrya/go2-stride/commit/f0731c04bc31b71ba3992a420c79c84cef072080) 从扩速第 400 次权重初始化，在 Colab T4 完成 200 次更新和 4,915,200 条转移。纯后退占 9.2%。第 200 次整套开发集 1/17，初始站停通过，高速后停止也单独通过。1.5／2.0 m/s 窗前向 RMSE 为 0.048／0.344 m/s，从静止单独接入 2.0 m/s 时末段前向中位速度达到 1.64 m/s。0.9 m/s 窗两组独占对角支撑为 48%／44%，同一窗口前向 RMSE 0.285 m/s，超过跟踪门槛。 [训练及本机开发回放](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-directional-run)

±0.35 m/s 独立横移的前漂从扩速末权重的 0.11–0.14 m/s 降到约 −0.01 m/s，实测横速约 ±0.40 m/s。−0.75 m/s 后退仍接近零。200 次权重可蹲下但随后起立误差 63 mm，低姿态运动出现非足接地。四份检查点在真实探针下均到开发起伏路终点。第 200 次起伏路的真实／遮蔽末位置分别为 5.88／0.87 m，遮蔽未到终点。四份权重都未完成高台阶或离散障碍清障。

在 75／130 mm 开发障碍和 70／120 mm 开发台阶上，三份扩速检查点各以 0.34／0.50／0.75 m/s 持续接近，36 条回放均未四足清障。离散障碍的第一次首碰由前足球触发，75 mm 组球底离第一块障碍顶面尚有 12–30 mm，130 mm 组有 60–79 mm。 [逐帧轨迹和复跑入口](https://github.com/Mtrya/go2-stride/releases/download/go2-perceptive-expanded-run/perception-crossing-speed-evidence.tar.gz)

后续从方向采样第 200 次权重开展地形配对，两组均增加中间难度、使用相同的障碍速度和布局，以及 150 次 PPO 更新。唯一组间变化是是否开启 [离散障碍摆足净空损失](https://github.com/Mtrya/go2-stride/pull/384)。检验首块前足净空、从首块到末块的逐足清障、路线通过，以及真静止和奔跑能力能否保留。
