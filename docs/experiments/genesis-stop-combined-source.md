# 强后退与正负三轴组合的动作来源对照

[#271](https://github.com/Mtrya/go2-stride/issues/271) 检验 #182 的第 200 与第 300 次平地三轴权重能否补齐 #269 的强后退和常规组合。在 #182 的负向组合中，第 200 次权重四足都有完整摆动但横移超限，第 300 次权重横移合格但左后足缺摆。#245 复用第 300 次权重时还发现前序后退影响左后足。本轮据此让每种正负向指令分别从站姿、前进后和后退后进入，逐足检查同一命令在不同起点的表现。 [#182](scaled-flat-three-axis-gpu.md) · [#245](reverse-combination.md) · [#269](genesis-stop-yaw-range.md) · [Ross 等](https://proceedings.mlr.press/v15/ross11a.html)

## 配置与复跑

Ubuntu CPU、MuJoCo 4.1.0、控制周期 20 ms。三组共用 #269 在 0.30 rad/s 开始介入的偏航候选和 4% 站停修正。两组在相同曲线处叠加来源动作，另一组作基线。负纵向在 0.10 至 0.30 m/s 平滑增加。正纵向需要三个轴同时非零，纵向在 0.24 至 0.35 m/s 平滑增加，横向和偏航系数分别在 0.18 m/s 与 0.35 rad/s 饱和，三项相乘。`smooth` 先将输入截在 0–1，再计算 `p²(3−2p)`。在 `tanh` 后的有界动作上插值，各 Actor 收到相同的三轴原请求。混合 CSV 用逐帧请求复算名义系数。本轮固定权重。

共用路线来自 #269 的原 55 条开发回放，另加四个含前序运动的组合工况、一个由正组合直接切换为负组合的工况，以及低速同号后退组合。记录三轴误差、正负方向、滑移与摆动、零位首秒和六秒停稳、再起步与逐足清障。满杆诊断、常规跟踪分别判断。预留地形留给最终验收。

从 #261 取 `narrow.pt`，从 #243 取 `turn-left.pt` 和 `turn-right.pt`，并将 #182 的 `training/policy-0200.pt`、`training/policy-0300.pt` 重命名为 `source-200.pt`、`source-300.pt`。与本轮归档代码及权重清单放在同一目录。 [#261 权重](https://github.com/Mtrya/go2-stride/releases/tag/genesis-stop-local-cpu) · [#243 来源权重](https://github.com/Mtrya/go2-stride/releases/tag/terrain-yaw-blend-cpu) · [#182 权重](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-three-axis-gpu)

```bash
git switch --detach 32809c38a20ffa7c4de5b2c301523028657fdeb0
input=/path/to/fixture
audit=/path/to/audit
previous=/path/to/genesis-stop-yaw-range
scratch=$(mktemp -d)
(cd "$input" && sha256sum -c weights-sha256.txt)
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 uv run --locked --extra genesis python "$input/run.py" "$input" "$scratch/result" --onset 0.30
python "$audit/audit-stop-target.py" "$scratch/result" > "$scratch/stop.jsonl"
python "$audit/summarize-stop-target.py" "$scratch/result" "$scratch/stop.jsonl" --combined-source
python "$audit/audit-genesis-stop-combined-source.py" "$scratch/result" "$previous"
python "$audit/audit-go2-gait-phase.py" "$scratch/result"
```

## 结果

30 条小样本和 183 条正式回放完成，104 项测试通过、2 项跳过。与 #269 的 55 条共同路线判定一致，跨作业浮点轨迹存在差异，纵向 RMSE 最大差 0.00147 m/s。以下均用同期对照。三组的 18 条非平地回放及两条纯右转与再起步对照轨迹逐字节一致，55 mm 障碍均在 7.00 s 四足通过。 [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47486689793)

| 来源 | 单轴强后退 | 常规正组合 | 常规负组合 | 直接正转负组合 | 平地六秒停稳 | 开发地形及停稳 | 固定右转 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线 | 0/2 | 0/3 | 0/3 | 0/2 段 | 37/37 | 10/10 | 6/6 |
| 第 200 次 | 2/2 | 3/3 | 0/3 | 1/2 段 | 37/37 | 10/10 | 6/6 |
| 第 300 次 | 2/2 | 3/3 | 1/3 | 2/2 段 | 37/37 | 10/10 | 6/6 |

第 200 次权重在三条常规负组合中左后足完成 14、17、15 次摆动，横移约 −0.301 至 −0.310 m/s，超过 −0.18 m/s 请求的误差门槛。第 300 次权重的横移约 −0.238 至 −0.244 m/s，站姿起步左后足摆动三次；前进、后退后经短停的两条路线左后足各仅一次。后退后再组合时左后足接地占比为 97%，连续支撑期间的水平滑速中位数为 0.034 m/s。三段录像各 250 帧，抽帧可见机身低伏，后退组合期间后足落地点变化；远侧足有遮挡，具体摆动次数来自逐足轨迹。第 200 次在 −0.30 m/s 后退时过快至约 −0.529 m/s，第 300 次仍通过该档。两组均未补齐低速负向组合。

第 300 次权重完成正、负三轴满杆并无摔倒。正向实测中位数 `(0.491, 0.168, 0.439)`，三轴同向比例 `100%、99%、89%`；负向实测 `(−0.440, −0.309, −0.221)`，同向比例 `100%、100%、99%`。负向偏航约为请求幅度的 15%。第 200 次权重在正向满杆时 2.72 s 摔倒，在负向满杆后近乎静止。基线负向满杆 4.46 s 摔倒，纵向仅约 2% 的有效帧与请求同向。

## 结论

第 300 次权重是当前更完整的组合动作来源，可用于下一步构建 Genesis 训练教师。两份来源在负组合上分别有更好的横移跟踪和左后足摆动，值得在同一前序状态上验证这两项能力能否共存。回放显示强后退、常规正组合、原站停及地形可以在一个教师中共存。正式交付仍需一份 Genesis 训练权重、自然步态、预留地形和实体手柄操作。

归档 SHA-256 为 `5178539555f7f0d1cea1e2a9692014b3e056d3bc4e5f70c5ee915d2a6019297f`。 [轨迹、复算和录像](https://github.com/Mtrya/go2-stride/releases/tag/genesis-stop-combined-source-cpu)
