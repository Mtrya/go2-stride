# 运动期髋外展正则

[#418](https://github.com/Mtrya/go2-stride/issues/418) 源于试玩时对低速收腿和高速外展的观察。Genesis 可对运动指令下四个髋外展关节相对名义角的平方偏差求和。使用左右镜像也会得到相同代价。零运动指令继续使用现有站立奖励。横移指令可按比例减轻此项，给侧向跨步留出余量。

参考 [LeggedGym-Ex 的 Go2 WTW 奖励](https://github.com/lupinjia/LeggedGym-Ex/blob/main/legged_gym/envs/go2/go2_wtw/go2_wtw.py) 选用四髋平方和。其 [配置](https://github.com/lupinjia/LeggedGym-Ex/blob/main/legged_gym/envs/go2/go2_wtw/go2_wtw_config.py) 采用 `-1.0` 奖励系数。Go2 Stride 采用从总奖励减去正代价的记法。两套策略的奖励和环境不同，建议 [#409](https://github.com/Mtrya/go2-stride/issues/409) 与 [#410](https://github.com/Mtrya/go2-stride/issues/410) 如要试验此项，在现有训练配置的 `[environment]` 从下列值开始，并保留同起点的默认值对照。

```toml
hip_pos = 0.3
hip_pos_lateral_scale = 0.5
```

用同一开发回放比较低速、对角小跑及高速段的髋角和足端侧向间距，同时检查横向与转向跟踪、真静止、蹲起和真崎岖通过。髋角减小只能说明该代价改变了关节构型，需结合足端和跟踪轨迹评价步态。现有策略继续使用 `hip_pos = 0.0`。暂无采用该代价后的训练结果。
