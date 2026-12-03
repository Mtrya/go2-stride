# 单一后退指令能否学出平地步态

[#51](https://github.com/Mtrya/go2-stride/issues/51) 检验现有本体观测、关节控制和奖励能否在平地学出后退。混合地形试验增加后退曝光后可以压低前漂，但几乎没有持续后退。固定指令试验先把后退步态的可学性与方向切换分开。 [混合地形对照](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-balanced-commands)

## 运行与判据

相对已发布固定前向配方，从同一训练源码 [b10a1a5](https://github.com/Mtrya/go2-stride/commit/b10a1a5198405558c729df1ab454c103eea5c729) 随机初始化，仅把 +0.5 m/s 改为 −0.5 m/s。Colab T4、Genesis 1.5.0、PyTorch 2.15.0+cu132，种子 1。使用相同的 1,024 个环境、24 步 rollout、200 次更新，计 4,915,200 条转移。 [固定前向对照](https://github.com/Mtrya/go2-stride/releases/tag/flat-ground-walking)

```bash
uv run --locked --extra genesis go2-genesis-train --device cuda --seed 1 --num-envs 1024 --rollout-steps 24 --iterations 200 --config configs/flat-ground-reverse.toml --output /tmp/go2-reverse
```

MuJoCo 发出 1 s 零指令、6 s 运动指令和 1 s 零指令。固定 −0.5 m/s 段通过条件为全程无摔倒，2–7 s 的前向中位数在 −0.65 到 −0.35 m/s，横向速度和偏航速度绝对值的中位数分别不超过 0.10 m/s 和 0.20 rad/s。另用 −0.25 和 +0.5 m/s 检查方向及速度响应，末段取 7.5–8.0 s 的平移速度范数中位数。

## 结果

| 更新次数 | −0.5 m/s 实测前向速度 | 横向速度绝对值 | 偏航速度绝对值 | 末段平移速度 |
| --- | ---: | ---: | ---: | ---: |
| 50 | −0.786 m/s | 0.056 m/s | 0.179 rad/s | 0.759 m/s |
| 100 | −0.643 m/s | 0.023 m/s | 0.095 rad/s | 0.644 m/s |
| 150 | −0.596 m/s | 0.024 m/s | 0.065 rad/s | 0.578 m/s |
| 200 | −0.566 m/s | 0.029 m/s | 0.030 rad/s | 0.558 m/s |

四个检查点在主序列跑满 8 s，第 100、150 和 200 次满足运动判据。第 200 次检查点两对对角足分别有 36 和 107 个仅该对触地的采样，支撑时间分配不均。在 −0.25 m/s 与 +0.5 m/s 指令下，其实测中位数分别为 −0.566 和 −0.534 m/s。固定前向对照在 +0.5 m/s 段实际为 +0.522 m/s，在 −0.5 m/s 段仍是 +0.440 m/s。

固定后退在该配方和种子下可学，且能从 Genesis 迁移到 MuJoCo。后退专家仍缺少速度调节、停步和切换方向的能力，可作为后续指令切换实验的候选初始化。所有回放只用平地开发场景。 [配置、权重、日志、速度及足端轨迹与录像](https://github.com/Mtrya/go2-stride/releases/tag/flat-ground-fixed-reverse)
