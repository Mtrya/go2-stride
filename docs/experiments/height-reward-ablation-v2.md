# 高度激励受控消融 v2

[#494](https://github.com/Mtrya/go2-stride/issues/494) 观察到高度课程能扩带但策略不跟踪高度，[#496](https://github.com/Mtrya/go2-stride/issues/496) 用两个受控续训检验“提高高度项权重能否在保持低速步态的前提下换来蹲起”。

## 方法

从 [go2-490-stage-b](https://github.com/Mtrya/go2-stride/releases/tag/go2-490-stage-b) 的 `policy-1800.pt` 续训 600 次，唯一变量是 `base_height`：

| 臂 | 配置 | `base_height` | 其余 |
| --- | --- | ---: | --- |
| H6 | [configs/perceptive-v2-height-h6.toml](../../configs/perceptive-v2-height-h6.toml) | 6.0 | 与 `perceptive-v2-stage-b.toml` 逐项相同 |
| H12 | [configs/perceptive-v2-height-h12.toml](../../configs/perceptive-v2-height-h12.toml) | 12.0 | 同上 |

1024 环境、seed 1、T4。每臂评开发集、0.18/0.24/0.27/0.31 m 四档站高探针、0.4/1.2/2.0 m/s 接触统计，并对最优检查点录三视角录像交独立视觉判读。

## 判据

- `height` 用例 RMSE ≤ 0.035 m，四档站高单调且误差缩小；
- 0.4 m/s 保持对角小跑，不退化回四拍爬行（接触统计 + 视觉判读）；
- 开发集通过数相对 `policy-1800` 的 7/17 不显著下降。

## 结果

（待补）
