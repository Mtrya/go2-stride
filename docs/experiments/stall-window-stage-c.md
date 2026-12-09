# 缩短停滞终止窗口（阶段 C）

[#516](https://github.com/Mtrya/go2-stride/issues/516) 检验 [#483](https://github.com/Mtrya/go2-stride/issues/483) 的停车套利能否只靠缩短 [#488](https://github.com/Mtrya/go2-stride/issues/488) 的停滞终止窗口打破：阶段 C `policy-0900` 在 120 mm 台阶前停住约 10 s，训练里 2.5 s 后终止，但 2.5 s × 约 1.89/步的存活分仍可能让“停车再重置”比“冒险攀爬”划算。

## 方法

- 从 [go2-509-stage-c](https://github.com/Mtrya/go2-stride/releases/tag/go2-509-stage-c) 的 `policy-0900`（SHA-256 `779946f9…`）续训 400 次，只改 `stall_termination_s`：
  - 1.2 s：[configs/perceptive-v2-stage-c-stall12.toml](../../configs/perceptive-v2-stage-c-stall12.toml)
  - 0.8 s：[configs/perceptive-v2-stage-c-stall08.toml](../../configs/perceptive-v2-stage-c-stall08.toml)
- 1024 环境、seed 1、T4；其余与阶段 C 逐项相同。开发集 0400，`--split dev --no-video`。
- 对照：阶段 C `policy-0900` 开发集 12/17，`stairs` 停在 x≈0.58 m、未摔倒、路线未完成。

## 结果

### 训练

| 臂 | 停滞终止次数 | 台阶最高档 crossing / failure | 障碍最高档 crossing / failure |
| --- | ---: | --- | --- |
| 阶段 C（2.5 s，900 次） | 136 | 523 / 1180 | 632 / 1117 |
| stall12（1.2 s，400 次） | 240 | 200 / 522 | 497 / 356 |
| stall08（0.8 s，350 次时） | 381 | 202 / 653 | 534 / 397 |

缩短窗口确实让终止触发次数增加 2–3 倍，但台阶最高档的 failure/crossing 比例没有下降（约 2.6–3.2，阶段 C 为 2.3），说明策略仍在台阶前停车并被终止。

### 开发集

| 检查点 | 开发集 | 变化 |
| --- | ---: | --- |
| 阶段 C 0900 | 12/17 | — |
| stall12 0400 | 11/17 | 失去 `low-friction`；`stairs` 仍失败，首次接触 1.514 s、最终 x=0.447 m、无摔倒 |
| stall08 0400 | 11/17 | 失去 `rough`，但 `push-forward` 转通过；`stairs` 首次接触 1.404 s、最终 x=0.709 m、z=0.410 m，基座越过了第一级立面所在位置（x=0.709 m、z=0.410 m），但路线仍未完成 |

stall12 的 11 项通过为 `stand`、两组停步、`walk-and-trot`、`running-stop`、`speed-change`、`six-directions`、`ramp`、`rough`、`push-left`、`high-friction`；失败 `height`、`stairs`、`obstacles`、`rubble`、`push-forward`、`low-friction`。stall08 的地形只通过 `ramp`（失去 `rough`），扰动项多过 `push-forward`，总数仍为 11/17。

## 结论

- 缩短停滞终止窗口不能干净地打破台阶前的停车：终止次数上升 2–3 倍，但 1.2 s 臂比阶段 C 更早停住（x=0.447 m vs 0.58 m）；0.8 s 臂虽然把基座推到 x=0.709 m、z=0.410 m（越过了第一级立面所在位置），路线仍未完成，而且丢掉了 `rough`。每次停车的即时 tracking 奖励没有变化，终止只截断未来回报，不足以改变停车与攀爬的逐步收益比。
- 这一轮排除的是“只改终止时长”的方案，保留的假设是 [#483](https://github.com/Mtrya/go2-stride/issues/483) 的收益对齐：非零前进指令下，站着不动不应继续拿接近满额的速度/偏航跟踪分。下一步应改每步奖励（例如地形 crossing 上的进度门控），而不是继续缩短终止窗口。
- 臂 stall08 在 350 次被 Colab 客户端超时中断，已从 `policy-0300` 续训 100 次补齐并评测；其结果并入本记录。

## 产物

- 两臂权重、训练日志与开发集 CSV：`go2-516-stall-window` Release（待发布）。
