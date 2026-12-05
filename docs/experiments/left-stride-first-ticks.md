# 左移的首批控制步

[#310](https://github.com/Mtrya/go2-stride/issues/310) 沿用 [#309](left-stand-paired-ppo.md) 中相同的停稳起点。每次均由 #299 权重完成开场 1 s 停步，之后给 +0.25 m/s 左移。以 #152 权重执行 0／1／2／3／5／10／25／50／100 个控制步后交给 #309 配对组第 100 次权重。全段由参考执行作为运动对照。最后一段停步统一由接手权重执行。原始 CSV 独立复算，全部 10 条轨迹均完成 400 步且无摔倒。相同交接时刻之前的机身轨迹和动作完全一致。

| 参考控制步 | 候选自行完成的运动时长 | 四足完整摆动 | 运动／末段停步 |
| --- | ---: | --- | --- |
| 0 | 6.00 s | 0／31／35／7 | 否／是 |
| 1 | 5.98 s | 0／30／34／7 | 否／是 |
| 2 | 5.96 s | 15／20／31／39 | 是／是 |
| 3 | 5.94 s | 19／18／30／45 | 是／是 |
| 5 | 5.90 s | 20／18／31／46 | 是／是 |
| 10 | 5.80 s | 20／16／30／47 | 是／是 |
| 25 | 5.50 s | 18／12／30／45 | 是／是 |
| 50 | 5.00 s | 14／12／28／40 | 是／是 |
| 100 | 4.00 s | 13／11／20／32 | 是／是 |

2 步即 40 ms，是这次固定停稳姿态下最早的有效交接点。左前足在交接后 1.68 s 第一次完成摆动，支撑滑速中位数为 0.118 m/s。速度后半段中位数为 +0.007 m/s 纵向、+0.346 m/s 横向、+0.158 rad/s 偏航。横移速度与偏航均接近该路线的误差门槛。沿用普通权重自主执行时，仍需重新验证接令换脚、滑移和各条回归路线。 [完整复放、数据与脚本](https://github.com/Mtrya/go2-stride/releases/tag/left-stride-two-tick-replay)

从 [#299](https://github.com/Mtrya/go2-stride/releases/tag/left-turn-reference-windows-t4) 取 `policy-entry-0100.pt`，从 [#152](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-stop-tracking-cpu) 取 `policy-0030.pt`，从 [#309](https://github.com/Mtrya/go2-stride/releases/tag/left-stand-paired-ppo-t4) 取 `candidate-stand/policy-0100.pt`，从 [#306](https://github.com/Mtrya/go2-stride/releases/tag/left-stride-entry-reference-mujoco) 取 `replay-left-entry.py`。在 [执行版本](https://github.com/Mtrya/go2-stride/commit/03770bb91850b1a91764da72511ec08b7622a0ed) 运行 `PYTHONPATH="$PWD/tools" uv run --locked python /path/to/replay-short-entry-checked.py /path/to/policy-entry-0100.pt /path/to/policy-0030.pt /path/to/candidate-stand/policy-0100.pt /path/to/replay-left-entry.py /path/to/new-output`。
