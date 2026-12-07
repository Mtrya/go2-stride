# 固定状态下的高度指令响应

[#410](https://github.com/Mtrya/go2-stride/issues/410) 的蹲起回放显示，目标高度从 0.16 m 调到 0.27 m 后，四份纯本体策略的实测平均高度各自变化不到 1 mm。为判断策略当下的动作对该字段有多敏感，可固定已存的 Actor 观察，逐帧比较两个高度命令下的关节目标。

从 [低姿行走参考发布包](https://github.com/Mtrya/go2-stride/releases/tag/go2-proprioceptive-low-walk-reference) 解出 `proprioception-low-walk-reference-results.tar.gz`，在仓库根目录运行以下命令。对同一权重的其他参考状态组分别运行，保持输入文件不变再比较新旧权重。

```sh
uv run --locked python tools/probe_height_response.py \
  /path/to/proprioception-low-walk-reference-control/policy-0100.pt \
  /path/to/proprioception-low-walk-references/control/rise.npz \
  outputs/height-response-control-0100-rise --low 0.16 --high 0.27
```

输出包括权重和参考文件的 SHA-256、各帧十二个关节目标的有符号差，以及逐帧 RMS 差的中位数和第 90 百分位数。差值为高指令分支减去低指令分支，单位是弧度。

| 权重 | 蹲下 / mrad | 起身 / mrad | 低姿走 / mrad |
| --- | ---: | ---: | ---: |
| 对照 50 | 2.73 | 3.79 | 3.00 |
| 对照 100 | 3.08 | 4.31 | 3.45 |
| 教师参考 50 | 2.21 | 2.52 | 2.52 |
| 教师参考 100 | 2.62 | 2.93 | 2.81 |

上表为逐帧 RMS 差的中位数。蹲下和起身使用 0.16／0.27 m，低姿走使用 0.18／0.27 m。四份发布权重在 22,400 个配对状态中的最大单关节目标差为 14.80 mrad。固定状态诊断衡量单步动作响应，蹲起、触地和速度仍按 [#372 的闭环规程](https://github.com/Mtrya/go2-stride/issues/372) 评估。[原始回放复核](https://github.com/Mtrya/go2-stride/issues/410#issuecomment-7488147663)
