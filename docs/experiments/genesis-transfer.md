# 单一策略教师与学生的双模拟器复核

[#249](https://github.com/Mtrya/go2-stride/issues/249) 复跑 #247 的冻结教师与固定示范、学生回标的第 2 轮权重，检查右转与常速后退是否已在 Genesis 的教师示范中丢失。复用 #177 双端复跑方法。根据 Ross 等对策略诱导状态分布的分析，学生的关节目标误差分别在教师与学生访问的状态上测量。 [#247](genesis-unified-distill.md) · [#177](scaled-flat-yaw-replay.md) · [Ross 等](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf)

## 配置与复跑

Ubuntu CPU、Genesis 1.5.0、MuJoCo 4.1.0，控制周期 20 ms，Genesis 固定摩擦倍率 1.0。平地从站姿执行 1 s 零指令、6 s 运动及 1 s 停步。运动为前进 0.50 m/s、后退 −0.50 和 −0.30 m/s、右转 −0.40 和 −0.25 rad/s、左转 +0.40 rad/s。另有全零命令和全程名义关节目标。Genesis 用脚端链接净竖向接触力超过 1 N 标记接触，MuJoCo 用足端球外部接触标记。每次完整摆动需两个相邻无接触采样后再次触地。速度及误差取运动后半，停步取末 0.5 s。记录每步的观测、关节目标和接触。

用 #241 的四份教师来源权重，从 #247 取 `training/fixed-2.pt` 和 `training/student-2.pt`。将权重和本次发布包的三个 Python 文件放在同一目录，按哈希核对后执行。 [#241](terrain-yaw-handoff.md) · [#247 权重](https://github.com/Mtrya/go2-stride/releases/tag/genesis-unified-distill-cpu) · [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47457776162)

```bash
git switch --detach 0258fe77b4f9a0182d85ceaadbcf6a70528f49c7
input=/path/to/fixture
scratch=$(mktemp -d)
(cd "$input" && sha256sum -c weights-sha256.txt)
uv run --locked --extra genesis python "$input/run.py" "$input" "$scratch/result"
python /path/to/audit-genesis-transfer.py "$scratch/result"
```

## 结果

97 项测试通过、9 项跳过。48 条正式回放均运行 400 步，无摔倒。独立复算初始观测、首次关节目标、速度、四足摆动、停步和同观测关节目标误差。初始观测的最大允许差为 1 × 10⁻⁶，首次关节目标为 2 × 10⁻⁶ rad，全部通过。

| 权重 | −0.40 rad/s 实测，Genesis / MuJoCo | −0.25 rad/s 实测，Genesis / MuJoCo | −0.50 m/s 实测，Genesis / MuJoCo | −0.40 rad/s 右后足摆动，两端 |
| --- | --- | --- | --- | --- |
| 教师 | −0.249 / −0.264 | −0.139 / −0.152 | −0.395 / −0.417 | 25 / 25 |
| 固定组第 2 轮 | −0.110 / −0.098 | −0.157 / −0.151 | −0.132 / −0.068 | 0 / 0 |
| 回标组第 2 轮 | −0.056 / −0.061 | −0.138 / −0.148 | −0.096 / −0.023 | 0 / 0 |

教师在两端的两档右转和 −0.50 m/s 后退均通过运动和停步。两份学生的两档右转以及两档后退都未通过运动。−0.25 rad/s 两份学生的右后足也均零完整摆动。左转运动均达标，固定组在 MuJoCo 随后停步超限。全程零指令时所有权重满足末段残速门槛，但三份网络仍出现至少有脚反复摆动，名义目标对照为零。

在教师自己的后退轨迹上，回标学生关节目标 RMS 差的后半段中位数为 98.9 和 102.1 mrad，−0.40 rad/s 右转为 37.7 和 36.7 mrad，前进为 6.9 和 7.0 mrad。即使在学生自己的后退轨迹上，误差仍为 85.2 和 85.4 mrad。复算原始归档 SHA-256 为 `30406e1f7ef3734351e2a0998b90bbe2ad7999fa5e2c6a87c24c7448bf57a394`。 [轨迹及复算](https://github.com/Mtrya/go2-stride/releases/tag/genesis-transfer-cpu)

## 结论

当前站姿指令下，两端教师都能实现常速后退与两档右转。两个训练产物在 Genesis 已表现出明显后退偏弱和右后足缺摆，且教师访问的状态上已经存在动作拟合偏差。下一轮可固定训练状态池和总优化预算，直接对照是否应均衡抽取右转、后退和各地形的样本。这里只复核站姿起步和平地，两端接触判据也有差异，未定位到具体网络通道或地形失效机制。
