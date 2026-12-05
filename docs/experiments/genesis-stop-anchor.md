# Genesis 停步训练中的非零动作约束

[#259](https://github.com/Mtrya/go2-stride/issues/259) 检验保留非零指令的已有动作，能否让单一 Go2 Actor 同时保住右转和学会静止。#257 直接拟合名义站姿后，地形末段的首秒停步达到 10/10，但六条右转运动全部失效。Wolczyk 等用蒸馏在强化学习微调中减少遗忘，启发本轮以训练起点的预测作为非零动作约束。 [#257](genesis-nominal-stop.md) · [Wolczyk 等](https://proceedings.mlr.press/v235/wolczyk24a.html)

## 配置与复跑

Ubuntu CPU、锁定的 Genesis 与 MuJoCo、20 ms 控制周期。使用 #257 两份冻结教师的配对训练状态、同一 `stop-stratified-2.pt`、每批 256 帧及相同采样索引。四轮各 150 次更新，随机种子 1、Adam 学习率 0.00005。三组均拟合 #257 名义标签，保留组对批内有非零指令的帧额外计算预测有界动作与冻结起点预测之间的均方误差，系数分别为 0、8、32。训练记录分别给出纯右转、其它运动、地形运动及归零阶段的动作 RMSE。回放直接加载普通 Actor。

回放涵盖 #257 的 27 条平地开发指令和十个开发地形的原版、六秒末段，并在平地加入 ±0.10 rad/s、±1.50 rad/s 及正负向三轴满杆。常规继续使用原速度和足端摆动门槛，再核对首秒、六秒和重启。满杆按已有操作者控制判读看各轴同向占比、实测速率幅值及摔倒前可用帧。沿用控制接口的全量程，预留地形继续用于最终验收。 [操作者控制判据](operator-control-extreme-commands.md)

从 #241 取四份教师权重，从 #253 取第 2 轮普通 Actor。把权重、六份实验 Python 文件与校验清单放在同一目录。 [#241](terrain-yaw-handoff.md) · [#253 权重](https://github.com/Mtrya/go2-stride/releases/tag/genesis-stratified-stop-cpu)

```bash
git switch --detach 6e41548060c6c7fd6d780763cd9fd3ad14dda47f
input=/path/to/fixture
scratch=$(mktemp -d)
(cd "$input" && sha256sum -c weights-sha256.txt)
uv run --locked --extra genesis python "$input/run.py" "$input" "$scratch/result"
python /path/to/audit-stop-target.py "$scratch/result" > "$scratch/mujoco-audit.jsonl"
python /path/to/audit-genesis-stop-anchor.py "$scratch/result" /path/to/genesis-nominal-stop
python /path/to/summarize-stop-target.py "$scratch/result" "$scratch/mujoco-audit.jsonl" --movement-anchor
python /path/to/audit-go2-gait-phase.py "$scratch/result"
```

## 结果

实际作业 104 项测试通过、2 项跳过。24 条小样本回放和 212 条正式回放均产生轨迹。四轮池规模、类别样本数和批索引哈希与 #257 相同。无约束组第 4 轮的权重 SHA-256 与 #257 名义第 4 轮一致。 [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47472934685)

| 权重 | 平地六秒组首秒 | 平地六秒停稳 | 六项右转运动 | 右转后首秒 | 地形首秒 | 地形六秒停稳 | 原地形通过 | 长停后前进 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 起点 | 1/29 | 0/29 | 6/6 | 0/6 | 0/10 | 0/10 | 9/10 | 2/2 |
| 无约束 | 23/29 | 10/29 | 0/6 | 6/6 | 10/10 | 2/10 | 9/10 | 2/2 |
| 系数 8 | 13/29 | 0/29 | 4/6 | 0/6 | 0/10 | 0/10 | 9/10 | 2/2 |
| 系数 32 | 6/29 | 0/29 | 4/6 | 0/6 | 0/10 | 0/10 | 10/10 | 2/2 |

系数 32 的纯右转动作相对起点 RMSE 为 4.5 mrad，地形运动为 4.3 mrad。无约束组相应为 45.1、32.5 mrad。系数 32 在站姿、前进后及后退后 −0.40 rad/s 指令中分别实测 −0.272、−0.270、−0.271 rad/s，右后足完整摆动为 1、2、1 次，起点为 2、4、5 次。系数 32 恢复 55 mm 障碍路线。常规正负向三轴组合及 −0.50 m/s 后退仍失败，前进中右前足支撑滑速中位数为 0.230 m/s，完全对角支撑占比为 12.3%。本轮普通权重的步态判断来自轨迹。

±0.10 rad/s 指令下，系数 32 实测 +0.065／−0.048 rad/s。平地满左、右转为 +0.204／−1.018 rad/s，用持续大杆量时的同向占比分别为 69.3% 和 100%。正向三轴满杆实测横移 −0.003 m/s，横移同向占 48.9%。负向三轴满杆在约 4.46 s 摔倒，摔倒前前向实测中位数为 +0.050 m/s，目标为 −1.0 m/s。小幅和极端结果不足以证明完整的操作者控制权。

## 结论

提高非零动作保持权重可恢复右转速度和开发越障，无法同时得到持续停稳。即使训练状态中的动作差只有数 mrad，闭环右后足仍会退步。后续可比较在单一 Actor 中限制站姿修正所作用的指令范围，检查从归零到小非零的连续性，以及闭环短停后右转。预留地形和实控录像仍待统一候选。

原始归档 SHA-256 为 `e1f0d02128d00232ebe1047385f19bd0e3a75de8e8045a93887cce3683964fe5`。 [权重、原始轨迹与复算](https://github.com/Mtrya/go2-stride/releases/tag/genesis-stop-anchor-cpu)
