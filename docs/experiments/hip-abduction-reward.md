# 运动期髋外展正则

[#418](https://github.com/Mtrya/go2-stride/issues/418) 源于试玩时对低速收腿和高速外展的观察。Genesis 可对运动指令下四个髋外展关节相对名义角的平方偏差求和。使用左右镜像也会得到相同代价。零运动指令继续使用现有站立奖励。横移指令可按比例减轻此项，给侧向跨步留出余量。

参考 [LeggedGym-Ex 的 Go2 WTW 奖励](https://github.com/lupinjia/LeggedGym-Ex/blob/main/legged_gym/envs/go2/go2_wtw/go2_wtw.py) 选用四髋平方和。其 [配置](https://github.com/lupinjia/LeggedGym-Ex/blob/main/legged_gym/envs/go2/go2_wtw/go2_wtw_config.py) 采用 `-1.0` 奖励系数。Go2 Stride 采用从总奖励减去正代价的记法。两套策略的奖励和环境不同，建议 [#409](https://github.com/Mtrya/go2-stride/issues/409) 与 [#410](https://github.com/Mtrya/go2-stride/issues/410) 如要试验此项，在现有训练配置的 `[environment]` 从下列值开始，并保留同起点的默认值对照。

```toml
hip_pos = 0.3
hip_pos_lateral_scale = 0.5
```

用同一开发回放比较低速、对角小跑及高速段的髋角和足端侧向间距，同时检查横向与转向跟踪、真静止、蹲起和真崎岖通过。髋角减小只能说明该代价改变了关节构型，需结合足端和跟踪轨迹评价步态。现有策略继续使用 `hip_pos = 0.0`。暂无采用该代价后的训练结果。

## 已发布策略的足端基线

从两份发布档案读取 `running-stop/velocity.csv` 与 `feet.csv`。使用每个前向指令段的最后 1 s（50 帧），按时间对齐四足与机身数据。每帧用左足球心的世界 Y 坐标减去右球心的世界 Y 坐标，分别取前、后足对的中位数。

| 前向指令（m/s） | 纯本体前／后（mm） | 前视前／后（mm） |
| ---: | ---: | ---: |
| 0.40 | 100.2／104.0 | 112.1／135.5 |
| 0.90 | 105.9／93.5 | 220.5／164.5 |
| 1.50 | 157.8／102.4 | 327.1／209.6 |
| 2.00 | 190.9／130.7 | 386.6／240.4 |

这些是固定直行指令下包含摆动相位的足端横向间距。历史档案没有逐髋关节角或机身朝向，0.90 m/s 及以上两条策略的前足同帧接触样本均为零，因此保留全帧间距。

新的固定验收回放将机身四元数 `base_quat_wxyz` 与实测髋角 `hip_abduction_rad` 写入 `body.csv`。髋角顺序为 FL、FR、RL、RR。按时间将 `body.csv` 和 `feet.csv` 对齐，用四元数把同轴左右足球心的世界坐标差旋转到机身坐标系，取其 Y 分量。按每个速度段报告髋角与足端间距，并结合正面及后方录像复核。

[纯本体预设回放](https://github.com/Mtrya/go2-stride/releases/tag/go2-preset-acceptance-dev) · [前视第 50 次更新回放](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-120mm-stairs)
