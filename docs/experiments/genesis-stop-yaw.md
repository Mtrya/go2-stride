# 专项右转与左转镜像的站停对照

[#267](https://github.com/Mtrya/go2-stride/issues/267) 检验专项右转和左转镜像能否在站停修正后恢复右后足摆动。#265 的开场后启用候选在前进后和后退后的 −0.40 rad/s 右转均出现右后足缺摆。Su 等在对称形态比较了镜像动作对转向的影响，本轮据此将左转镜像与原专项右转并列，在同一开场和站停策略上比较。 [#265](genesis-stop-startup.md) · [Su 等](https://arxiv.org/html/2403.17320#S6.SS4)

## 配置与复跑

Ubuntu CPU、MuJoCo 4.1.0、20 ms 控制周期。基线固定 #265 首次收到运动指令后才启用的 4% 站停修正，归零动作渐入时间为 0.24 s。两组沿用 #243 的窄偏航混合，`smooth(abs(wz) / 0.40) × (1 − smooth(hypot(vx,vy) / 0.20))`，在有界关节动作上插值。正向偏航均用 #241 左转权重，负向偏航分别用 #241 右转权重和同一左转权重的矢状镜像。镜像交换左右关节和动作，依据极向量、轴向量和髋关节的手性变号。测试名义关节角、64 组随机观测和两次反射还原。本轮固定来源权重做闭环回放。 [#241](terrain-yaw-handoff.md) · [#243](terrain-yaw-blend.md) · [#99](https://github.com/Mtrya/go2-stride/issues/99)

沿用 #265 的 55 条开发路线及其前序动作。常规运动按后半段速度误差和每足至少两次完整摆动评分。纯偏航还要求实测中位数方向正确且达到请求幅值的一半。停步检查归零首秒，以及六秒停步阶段最后两秒的残速与接地。满杆诊断按实际请求方向和摔倒前轨迹单独计分。预留地形保留到最终验收。

从 #261 归档取得 `narrow.pt`，从 #241 或 #243 的来源权重资产取得 `turn-left.pt` 和 `turn-right.pt`，与本轮归档的复跑脚本和 `weights-sha256.txt` 放入同一目录。 [#261 权重](https://github.com/Mtrya/go2-stride/releases/tag/genesis-stop-local-cpu) · [#243 来源权重](https://github.com/Mtrya/go2-stride/releases/tag/terrain-yaw-blend-cpu)

```bash
git switch --detach af9ae53d24c3f67887ecb190126fa47ff21ca94c
input=/path/to/fixture
audit=/path/to/audit
previous=/path/to/genesis-stop-startup
scratch=$(mktemp -d)
(cd "$input" && sha256sum -c weights-sha256.txt)
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 uv run --locked --extra genesis python "$input/run.py" "$input" "$scratch/result"
python "$audit/audit-stop-target.py" "$scratch/result" > "$scratch/stop.jsonl"
python "$audit/summarize-stop-target.py" "$scratch/result" "$scratch/stop.jsonl" --yaw
python "$audit/audit-genesis-stop-yaw.py" "$scratch/result" "$previous"
python "$audit/audit-go2-gait-phase.py" "$scratch/result"
```

## 结果

24 条小样本和 165 条正式回放生成速度、足端及动作轨迹。104 项测试通过、2 项跳过。基线的 55 条回放与 #265 开场后启用组逐字节一致；两种修正的 20 条开发地形回放也与基线逐字节一致。标准与延长的两条 55 mm 障碍路线均在 7.00 s 四足清障。 [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47481268258)

| 方案 | −0.25 右转 | −0.40 右转 | 两档左转 | 右转后首秒及六秒停稳 | 平地六秒停稳 | 开发地形清障及站停 | 再起步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线 | 3/3 | 0/3 | 6/6 | 6/6 | 31/31 | 10/10 | 2/2 |
| 专项右转 | 0/3 | 3/3 | 6/6 | 6/6 | 31/31 | 10/10 | 2/2 |
| 左转镜像 | 0/3 | 3/3 | 6/6 | 6/6 | 31/31 | 10/10 | 2/2 |

在站姿、前进后和后退后的三个 −0.40 rad/s 工况中，右后足完整摆动次数依次由 `1/0/0` 变为专项组 `25/25/25` 和镜像组 `20/21/20`。后退后右后足最长连续接地由 3.06 s 缩至 0.20 s 和 0.44 s。专项组该档实测偏航约 −0.264 rad/s，横向中位数约 −0.087 m/s。镜像组约 −0.282 至 −0.291 rad/s，横向中位数 +0.080 至 +0.090 m/s。

−0.25 rad/s 下专项组仍有四足摆动，横向实测约 −0.110 m/s，超过 0.10 m/s 门槛。镜像组横向实测约 −0.014 至 −0.018 m/s，左后足完整摆动仅 `1/0/0`。从 −0.25 直接换为 −0.40 再转向，三组各有三个运动段通过，专项组和镜像组均在第一个 −0.25 段失分。该四段换令的最大单关节归一化动作跳变分别为 0.88、0.83 和 0.96。

正向单轴满杆实测中位偏航由 +0.204 升至 +0.777 rad/s，两修正组在评分窗口内方向一致。负向单轴满杆基线、专项和镜像分别为 −1.018、−1.125、−0.811 rad/s。镜像组在 −0.03 rad/s 请求下反向至 +0.012 rad/s。三组的常规正负三轴组合和 −0.50 m/s 后退仍未通过，负向三轴满杆均在 4.46 s 摔倒。正向满杆组合横向为 −0.003 m/s，与 +0.50 m/s 请求同向的帧约 49%。本轮的步态判读来自足端轨迹。

## 结论

专项右转和镜像均恢复了较大幅度右转的右后足摆动。保留基线的 −0.25 rad/s 区间、在较大右转幅值启用专项组值得下一轮核对。它能否覆盖中间幅值、在正负换令时保持动作连续，以及能否经 Genesis 训练进入单一运行权重，均需另行验证。三轴组合和强后退仍是主交付缺口。 [独立验收 #27](https://github.com/Mtrya/go2-stride/issues/27)

原始归档 SHA-256 为 `fc478ce95eeb937cc2ebe64bc84268bcf5069aa9a99613aab44a6fc07334c19a`。 [轨迹、配置和复算](https://github.com/Mtrya/go2-stride/releases/tag/genesis-stop-yaw-cpu)
