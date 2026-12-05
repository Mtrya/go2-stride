# Genesis 近零指令的连续站姿修正

[#261](https://github.com/Mtrya/go2-stride/issues/261) 检验把站姿动作限制在接近零指令的范围内，能否同时停稳、保持运动并响应小幅遥控。#259 恢复了部分右转并通过十条开发地形，但未通过六秒停稳。Johannink 等将固定基础控制与学习修正叠加，启发本轮在动作结构中控制修正的范围。 [#259](genesis-stop-anchor.md) · [Johannink 等](https://arxiv.org/abs/1812.03201)

## 配置与复跑

固定 #259 系数 32 的第 4 轮权重，用同一起点训练站姿分支。复用 #257 的 Genesis 配对状态和 0.24 s 名义动作目标，只用平地非零指令之后的归零帧。Ubuntu CPU、20 ms 周期、种子 1、Adam 学习率 0.00005，四轮各 300 次更新，每批 256 帧，半批从归零首秒抽取，另一半从所有归零帧抽取。

三组分别沿用基础动作、应用全量程 4% 和 8% 的近零修正。令 `p` 为三个轴各自按固定接口全量程归一后绝对值的最大值。试验组以 `smoothstep(clamp(1 − p / band, 0, 1))` 的权重从基础有界动作插值到站姿动作。相同观测下，范围外的输出与基础一致，三轴请求原样进入本体策略。试验检查点含两个子网络和同一套控制参数，由归档提供的加载器重建。修正在开场零指令也会启用。另做直接输入 −0.40 rad/s 右转再归零的回放，核对首次归零前各组速度、位置、接触和动作的逐帧一致性。

正式覆盖 27 条已有平地开发指令、十条开发地形的原版和延长归零、直接右转、三条低幅阶梯及四条满杆回放。小幅阶梯沿各轴分别设定 ±2%、±4%、±6%、±10% 全量程，记录每段后半的实际值。极端组沿用先前同向率判据，单独记录摔倒及可用帧。地形通过、足端摆动和停步保留原判据。预留地形用于最终验收。 [操作者判据](operator-control-extreme-commands.md)

从 #241 获取四份冻结动作权重，从 #259 获取 `training/anchor-32-4.pt`，与六份实验 Python 文件和校验清单放在同一目录。 [#241](terrain-yaw-handoff.md) · [#259 归档](https://github.com/Mtrya/go2-stride/releases/tag/genesis-stop-anchor-cpu)

```bash
git switch --detach 9dcd8080ec945ec27456544fffb886138d50d777
input=/path/to/fixture
scratch=$(mktemp -d)
(cd "$input" && sha256sum -c weights-sha256.txt)
uv run --locked --extra genesis python "$input/run.py" "$input" "$scratch/result"
python /path/to/audit-stop-target.py "$scratch/result" > "$scratch/mujoco-audit.jsonl"
python /path/to/summarize-stop-target.py "$scratch/result" "$scratch/mujoco-audit.jsonl" --near-zero
python /path/to/audit-genesis-stop-local.py "$scratch/result"
python /path/to/audit-go2-gait-phase.py "$scratch/result"
```

## 结果

104 项测试通过、2 项跳过。24 条小样本和 165 条正式回放均有轨迹。直接右转回放的首次归零前，三组的 300 帧速度、机身位置、足端接触和动作完全一致。固定观测的三轴扫描中，范围外的原始动作输出逐点相等。站姿分支第 4 轮在 10,000 个训练归零帧上的目标误差为 0.0342 rad。 [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47475963030)

| 方案 | 平地六秒停稳 | 六项右转运动 | 右转后首秒 | 地形首秒 | 地形六秒停稳 | 开发地形通过 | 长停后前进 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 基础动作 | 0/31 | 4/6 | 0/6 | 0/10 | 0/10 | 10/10 | 2/2 |
| 4% 修正 | 31/31 | 3/6 | 6/6 | 10/10 | 10/10 | 9/10 | 2/2 |
| 8% 修正 | 31/31 | 3/6 | 6/6 | 10/10 | 10/10 | 9/10 | 2/2 |

55 mm 障碍是两个修正共同丢失的路线。开场 0.60 s 归零末帧的机身高度由基础组的 0.266 m 变为 0.242 m。之后所有非零指令均在修正范围外，基础组的全足清越时刻为 7.00 s，两个修正组全程未清障，末段可站稳。前进经 1 s 停顿后再给 −0.40 rad/s，两种修正仍实测约 −0.270 rad/s，右后足由两次摆动变为零。后退后同样右转，右后足从一次变为零。两组的长停后重新前进均通过。

平地后半段的实测前速在 +0.02 m/s 输入时为基础 +0.062、4% 组 −0.001、8% 组约 0.000 m/s。+0.03 rad/s 的实测偏航分别为 +0.033、+0.001、+0.002 rad/s。+0.06 rad/s 时 4% 组仍约 +0.045 rad/s，8% 组约 +0.001 rad/s。正向三轴满杆的横移同向占比在两个修正组均约为 50.4%。负向三轴满杆约 4.50 s 摔倒，摔倒前前向实测 +0.049 m/s，指令为 −1.0 m/s。动作连续性已通过固定观测检查，实际连续遥控响应仍存在上述缺口。

## 结论

同一实验检查点中的站姿分支恢复了持续静止，且小幅响应受影响的范围随修正范围变宽。两组共有的启动姿态差和障碍退步，支持在同一基础权重上配对保留开场零指令动作，再单独检验短停过渡。需要继续查证常规组合、右后足步态、预留地形与实际手柄操作。此次普通回放有逐足轨迹，未录制新录像。

归档 SHA-256 为 `1f03b211f6002264cba48ba99433d9cfa80785a8be3bc06c0abfc47e02ed364d`。 [检查点、原始轨迹与复算](https://github.com/Mtrya/go2-stride/releases/tag/genesis-stop-local-cpu)
