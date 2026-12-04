# 同次训练检查点之间的停步和两档障碍

[#221](https://github.com/Mtrya/go2-stride/issues/221) 检查同一次训练的第 250 和 500 步之间，是否有固定权重同时恢复两档障碍并保住已有停步。#217 均匀组两个检查点各通过 9/10 个开发地形，前者缺 30 mm，后者缺 55 mm。前者已有 12/12 个运动后停步和四条完整平地路线。Wortsman 等在共享初始化的微调权重间用平均参数构造固定模型，本实验用同次训练限制变化范围，依照实际闭环回放判断。 [#217 记录](terrain-stop-obstacle-retention.md) · [Wortsman 等](https://proceedings.mlr.press/v162/wortsman22a.html)

## 方法与复跑

使用 Ubuntu CPU、锁定的 MuJoCo 4.1.0 和 20 ms 控制周期。以第 250 步参数为起点，沿 Actor 权重向第 500 步移动 25%、50%、75%。三份新权重保留第 250 步的非 Actor 参数和控制配置。两端点和三个比例共用开发种子 103 的十个场景、十条固定平地路线和八条延长停步路线。预留地形保留用于最终验证。 [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47432836369)

从实验归档取 `run.py`、`evaluate.py` 和 `weights-sha256.txt`。从 #217 的归档取 `uniform/policy-0250.pt` 和 `uniform/policy-0500.pt`，分别另存为 `uniform-0250.pt` 和 `uniform-0500.pt`，与两个脚本放在同一目录。

```bash
git switch --detach fa4f7f9d891cd27928fb2f84595c3b5d978ec48f
fixture=/path/to/fixture
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c weights-sha256.txt)
uv run --locked python "$fixture/run.py" "$fixture" "$scratch/result"
```

解压审计脚本包后，用 `python audit-terrain-stop-checkpoint-blend.py "$scratch/result"` 复算平地、地形和延长停步。原始归档 SHA-256 为 `41df85694cceb3ac9b977209d54c92507ce5a06f099ce238b04c4abd4b32ff17`。 [权重与逐帧轨迹](https://github.com/Mtrya/go2-stride/releases/tag/terrain-stop-checkpoint-blend-cpu)

## 结果

作业 88 项通过，15 项跳过。复算五份权重共 140 条回放。40 条延长回放均无摔倒，前 400 帧与同权重的单运动回放逐项相同。全部权重都通过 10/10 次起步前静止和 12/12 个运动后停步段。

| 第 500 步参数占比 | 开发地形 | 四足清障 30／55 mm (s) | 连续半秒达标 | 运动段 | 完整平地 |
| --- | ---: | --- | ---: | ---: | --- |
| 0% 端点 | 9/10 | 5.98／7.42 | 8/8 | 5/12 | 前进、左转、前向组合、再起步 |
| 25% | 8/10 | 5.98／— | 8/8 | 3/12 | 前进、再起步 |
| 50% | 10/10 | 6.00／7.56 | 8/8 | 3/12 | 前进、再起步 |
| 75% | 8/10 | 6.00／— | 8/8 | 3/12 | 前进、再起步 |
| 100% 端点 | 9/10 | 6.02／5.98 | 3/8 | 3/12 | 前进、再起步 |

四足越过障碍和在侧界内到达终点分别判定。例如上表 100% 端点虽有 55 mm 四足清障时间，整条路线仍未通过。50% 配比权重的十个地形末段零指令都达到参考速度门槛。其左转时右后足没有完整摆动，前向组合的横向绝对误差中位数为 0.104 m/s，超过 0.10 m/s 门槛。

## 结论

50% 配比实现了开发地形与停步兼顾，但未保住第 250 步通过的左转和前向组合两条平地路线，未达到本实验完整保留条件。将它作为开发地形与停步对照，同时保留第 250 步权重作为运动参照。继续用固定权重复跑后退、左移和组合指令。
