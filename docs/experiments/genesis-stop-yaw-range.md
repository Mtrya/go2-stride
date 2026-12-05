# 连续右转混合的中间幅度与换向

[#269](https://github.com/Mtrya/go2-stride/issues/269) 检验连续混合能否保留基础策略的 −0.25 rad/s 和专项动作的 −0.40 rad/s，同时覆盖中间右转幅度。上一轮基线在较小幅度通过，较大幅度右后足缺摆；专项组在较大幅度通过，较小幅度横移超限。Margolis 和 Agrawal 在训练中按网格采样速度指令。本轮借用分格思路，在混合区间内增加五档定量回放，并增加有限速率的输入变化。 [#267](genesis-stop-yaw.md) · [Margolis 与 Agrawal，第 3.2 节](https://arxiv.org/abs/2212.03238)

## 配置与复跑

Ubuntu CPU、MuJoCo 4.1.0、20 ms 控制周期。固定 #267 的开场、站停和左右专项权重。负偏航混合比较原 `smooth(|wz|/0.40)` 与 `smooth((|wz|−onset)/(0.40−onset))`，`onset` 取 0.25、0.30 rad/s。正偏航沿用原曲线，三组共用 0.20 m/s 的平移衰减。`smooth` 将参数限制在 0 至 1 后计算 `p²(3−2p)`。在有界关节动作上插值，操作者实际指令原样进入各个 Actor。权重固定。

沿用 55 条开发路线，增加从站姿、前进后、后退后进入五档中间右转的 15 条路线，以及两种速率的右转推杆与回杆、一条从左转穿过零位到右转的路线，三组各 73 条。固定右转仍按逐段速度误差、方向与半幅响应、每足至少两次完整摆动及归零停稳判断。阶梯变化每次 0.025 rad/s，间隔 0.04、0.12 或 0.08 s。报告持续段与回杆表现、绝对横移速率、相邻动作变化，以及过零后的转向反应。预留地形用于最终验收。

从 #261 归档取得 `narrow.pt`，从 #243 来源权重资产取得 `turn-left.pt` 与 `turn-right.pt`。将三者与本轮归档脚本放在同一输入目录。 [#261 权重](https://github.com/Mtrya/go2-stride/releases/tag/genesis-stop-local-cpu) · [#243 来源权重](https://github.com/Mtrya/go2-stride/releases/tag/terrain-yaw-blend-cpu)

```bash
git switch --detach a772d1c94fa0d3973413e860338e2fccfd493ce6
input=/path/to/fixture
audit=/path/to/audit
previous=/path/to/genesis-stop-yaw
scratch=$(mktemp -d)
(cd "$input" && sha256sum -c weights-sha256.txt)
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 uv run --locked --extra genesis python "$input/run.py" "$input" "$scratch/result"
python "$audit/audit-stop-target.py" "$scratch/result" > "$scratch/stop.jsonl"
python "$audit/summarize-stop-target.py" "$scratch/result" "$scratch/stop.jsonl" --yaw-range
python "$audit/audit-genesis-stop-yaw-range.py" "$scratch/result" "$previous"
python "$audit/audit-go2-gait-phase.py" "$scratch/result"
```

## 结果

30 条小样本和 219 条正式回放完成。104 项测试通过、2 项跳过。原曲线的 55 条复用路线与 #267 的专项组逐字节一致。两个候选的 20 条开发地形路线及三个 −0.40 rad/s 固定右转工况与原曲线的速度、足端、动作轨迹逐字节一致。55 mm 障碍仍在 7.00 s 清障。 [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47483410516)

| 负向混合 | −0.25 | −0.275 | −0.30 | −0.325 | −0.35 | −0.375 | −0.40 | 平地六秒停稳 | 开发地形及停稳 | 再起步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原曲线 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 3/3 | 3/3 | 49/49 | 10/10 | 2/2 |
| 0.25 开始 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 49/49 | 10/10 | 2/2 |
| 0.30 开始 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 49/49 | 10/10 | 2/2 |

在后退后接 −0.35 rad/s 的代表工况中，原曲线和两个候选右后足各有 25 次完整摆动。横移误差中位数由 0.1013 降至 0.0894 和 0.0732 m/s，跨过原 0.10 m/s 门槛；偏航中位数分别为 −0.240、−0.245、−0.234 rad/s。六段录像均成功解码。抽看固定右转和左右换向的连续画面可见低伏抬落和换向时短暂伸步，远侧足有遮挡。每足摆动和接触结论以逐足轨迹复算为准。

两种推杆速度和跨零换向共九次均走完并在末段停稳。跨零换向从请求首次到零至实测连续三帧低于 −0.02 rad/s，三组均为 0.08 s。跨零换向在右转请求不小于 0.25 rad/s 的窗口中，横移速率中位数由 0.094 降至 0.088 和 0.086 m/s，动作边界最大跳变量由 1.133 降至 1.066 和 0.964。慢推右转的最大边界跳变量从 0.803 升至 1.087 和 1.062。路线位移、足端连续接触和跳变量均可从复算包检查。原四段直接换令由 3/4 改善到两候选均 4/4。

## 结论

把右转专项动作延后启用，使两组在固定开发样本中都达到 21/21 次合格右转，同时保住清障、站停和再起步。后续三轴混合对照采用 0.30 组，依据是其三条渐变诊断横移略低，且跨零换向的动作边界跳变量最小。慢推的大动作跳变仍需关注，常规正负三轴和强后退也未达标。负向三轴满杆仍在 4.46 s 摔倒。这份回放给出下一轮开发基线，单权重训练、预留场景及实体手柄验收仍待完成。

原始归档 SHA-256 为 `47dcc6b44356a560d36abff5d6508b9255de31ac811d933836e545b2a7a5c36a`。 [轨迹、配置、复算与录像](https://github.com/Mtrya/go2-stride/releases/tag/genesis-stop-yaw-range-cpu)
