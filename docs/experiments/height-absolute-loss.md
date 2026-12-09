# 绝对误差高度项

[#494](https://github.com/Mtrya/go2-stride/issues/494) 的方案 1 建议把高度平方误差换成归一化/指数/高斯跟踪项，让大误差处也有稳定梯度；[#496](https://github.com/Mtrya/go2-stride/issues/496) 已证明单纯提高 `base_height`（6/12）不会产生蹲起。本实验检验绝对误差项：`base_height × |h - h_target|`。

## 方法

- `VelocityTrackingConfig` 新增 `base_height_loss: "square" | "absolute"`，默认 `square` 保持既有行为；`absolute` 使用绝对误差。
- 从 [go2-490-stage-b](https://github.com/Mtrya/go2-stride/releases/tag/go2-490-stage-b) 的 `policy-1800.pt` 续训 600 次：`base_height = 6.0`、`base_height_loss = "absolute"`，其余与 `configs/perceptive-v2-stage-b.toml` 逐项一致（[configs/perceptive-v2-height-abs6.toml](../../configs/perceptive-v2-height-abs6.toml)）。
- 对照是现成的 [H6](height-reward-ablation-v2.md)：同权重、平方项、同初始化、同预算。

## 结果

（待补）
