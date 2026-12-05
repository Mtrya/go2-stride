# 双向原地转的短接管回放

[#322](https://github.com/Mtrya/go2-stride/issues/322) 区分第 1,000 次 PPO 权重的起步换脚与持续换脚。该权重在左右原地转各有一只内侧后足零次完整摆动，[#320](pure-yaw-inner-hind-stance.md) 的额外长支撑惩罚也未恢复双向原地转。参考策略使用 [#314 的第 500 次权重](sagittal-ppo-flat-gait.md)。

## 同一停稳状态

由第 1,000 次权重先执行 1 s 零指令。保存 MuJoCo 完整数据和上一动作，然后从这一状态分支执行 +0.40 或 −0.40 rad/s、持续 6 s，最后停 1 s。每个方向使用无接管、先由参考执行 2、10、50 个 20 ms 控制步，以及参考执行全部 300 个运动控制步。有限接管过后，换回第 1,000 次权重执行剩余运动和停步。全运动对照也由第 1,000 次权重停步。

复核每个分支启动前的积分状态和上一动作相同，同方向的第一个 Actor 观测也相同。无接管的两个分支与从零开始的普通 MuJoCo 回放逐帧一致。Colab CPU 使用 MuJoCo 4.1.0。10 条轨迹均跑满 400 步，均能在最后一段停稳。

## 持续换脚

下表只计切回后完成的动作，计数依次为左前／右前／左后／右后。全运动对照的运动段由参考权重完成。

| 参考控制时长 | 左转摆动 | 右转摆动 | 左／右偏航中位数（rad/s） |
| --- | --- | --- | --- |
| 0 | 21／22／0／2 | 23／22／2／0 | +0.365／−0.358 |
| 0.04 s | 21／22／0／1 | 23／22／2／0 | +0.367／−0.359 |
| 0.20 s | 23／22／0／2 | 22／23／1／0 | +0.367／−0.355 |
| 1.00 s | 20／19／0／0 | 19／19／2／0 | +0.365／−0.358 |
| 全运动 | 5／20／18／20 | 17／12／16／12 | +0.460／−0.457 |

参考权重从候选自己的站姿接令，两个方向都能换四只脚。有限接管后三个窗口都重新出现原来的内侧后足固定支撑，即使已经由参考控制过完整的 1 s。结果将下次训练的目标从单独启动动作扩到接管后的持续换脚；证据范围是这两份权重、这个起始状态与这三段接管长度。

## 复跑

检出 [执行源码](https://github.com/Mtrya/go2-stride/commit/a67dbaceef18c763df54912ab914bd0f47f6bb7c)。[回放包](https://github.com/Mtrya/go2-stride/releases/tag/bidirectional-yaw-prefix-review) 含共享快照、逐帧轨迹、Actor 输入和动作，以及 `prefix.py`。第 1,000 次与第 500 次权重来自 [#314 发布](https://github.com/Mtrya/go2-stride/releases/tag/sagittal-ppo-flat-gait-t4)。

```bash
PYTHONPATH="$PWD/src:$PWD/tools" uv run --locked python /path/to/prefix.py \
  /path/to/policy-1000.pt /path/to/policy-0500.pt /tmp/bidirectional-yaw-prefix
```
