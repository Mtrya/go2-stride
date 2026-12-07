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
