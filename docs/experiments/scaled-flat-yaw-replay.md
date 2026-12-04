# 双模拟器复核三轴候选的偏航响应

[#177](https://github.com/Mtrya/go2-stride/issues/177) 检查 #165 的双向偏航失败是否已出现在训练模拟器中，并量化只更改偏航指令时关节目标的变化。使用 #152 四向起点和 #165 三轴续训第 20、60 次权重。 [配对续训记录](scaled-flat-three-axis-continuation.md) · [双模拟器复跑方法](scaled-flat-simulator-replay.md)

## 配置与判据

在 Ubuntu CPU 用锁定的 Genesis 1.5.0 与 MuJoCo 4.1.0。每条从相同站姿运行确定性控制，周期 20 ms。Genesis 足端摩擦倍率固定为 1.0。用 1 s 零指令、6 s 运动和 1 s 停步，分别评估 ±0.4 rad/s 原地转向，以及 `(0.35, 0.18, 0.35)` 和 `(-0.35, -0.18, -0.35)` 组合。另跑全程零指令和固定名义关节目标。在 4–7 s 比较机身速度。每一状态固定本体和两轴平移指令，仅替换偏航指令为 0、+0.4 或 −0.4 rad/s，然后计算两份关节目标之间的 RMS 差。保留提前结束及原因。 [实跑作业](https://github.com/Mtrya/go2-stride/actions/runs/47371312835)

从归档取 `run.py`、`transfer_replay.py`，将 #152 的 `policy-0030.pt` 和 #165 `three-axis` 目录中的 `policy-0020.pt`、`policy-0060.pt` 分别保存为 `source.pt`、`three-axis-0020.pt`、`three-axis-0060.pt`，放入同一目录。核对归档的 `weights-sha256.txt` 后，从实验标签的仓库根目录复跑。独立复核脚本从原始 36 条轨迹重算了全部摘要速度、探针中位数和初始观测差。

```bash
git switch --detach scaled-flat-yaw-replay-cpu
fixture=/path/to/yaw-replay-input
scratch=$(mktemp -d)
uv run --locked --extra genesis python "$fixture/run.py" "$fixture" "$scratch/result"
python /path/to/audit-yaw-replay.py "$scratch/result"
```

## 结果

三份权重的两端初始观测逐项相同。固定名义关节目标时，两个模拟器的偏航中位数绝对值均低于 `1.4 × 10⁻⁸` rad/s。以下是纯偏航运动段及对应零指令回放的偏航中位数，单位 rad/s。

| 权重 | 模拟器 | 零指令 | +0.4 左转 | −0.4 右转 |
| --- | --- | ---: | ---: | ---: |
| 起点 | Genesis | −0.0199 | −0.0216 | −0.0143 |
| 起点 | MuJoCo | −0.0411 | −0.0397 | −0.0358 |
| 三轴 20 | Genesis | −0.0147 | −0.0194 | −0.0152 |
| 三轴 20 | MuJoCo | −0.0660 | −0.0624 | −0.0541 |
| 三轴 60 | Genesis | −0.0261 | −0.0253 | −0.0226 |
| 三轴 60 | MuJoCo | −0.0527 | −0.0546 | −0.0503 |

在纯偏航回放的相同状态切换 +0.4 与 −0.4 rad/s，关节目标 RMS 差中位为 3.44–3.78 mrad。两端的响应量级相近，闭环仍保持同向小幅偏航。第 20 次权重在组合前进中，Genesis 实测 `(vx, vy, wz) = (0.301, 0.204, 0.438)`，完整运行 400 步。MuJoCo 对应为 `(0.389, 0.280, 0.468)`，在停步段第 392 步倾倒。起点和第 60 次权重在两个模拟器均未进入该组合指令的统计窗口。组合后退全程未摔倒，两个模拟器所有权重的实测偏航中位均偏离目标 −0.35 rad/s 超过 0.20 rad/s。 [逐帧数据和独立复核](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-yaw-replay-cpu)

## 结论

有限三轴续训的纯偏航失败在 Genesis 和 MuJoCo 均可复现。偏航指令会改变关节目标，但实测变化小，且不足以形成双向转向。组合前进第 20 次权重另有跨模拟器的停步失稳。下一步可以在匹配的三轴续训中单独检验 Actor 的偏航指令输入幅度，沿用同状态动作探针和固定回放，但仍须用闭环轨迹判断是否真正取得持续转向。 [主工单 #126](https://github.com/Mtrya/go2-stride/issues/126)
