# 多速度档的平地步态与地形保留

[#360](https://github.com/Mtrya/go2-stride/issues/360) 检查遥控更高的前进速度能否形成可控的快小跑，同时改善中速换脚并保留原有越障和停步。用 [四布局冻结版](four-layout-offline-validation.md) 作参照。步态由同角度、同仿真时间的 MuJoCo 录像判断，结合逐足接触记录核对不对称换脚、后足长支撑和滑移。

## 从 1.00 m/s 扩到 1.20 m/s

从四布局冻结权重续训。在原 PPO、关节控制和开发地形课程下，把平地指令采样的 35% 换成纯前进 1.20 m/s。Colab Tesla T4 用种子 1、1024 个环境、24 步采样，每 15 次保存检查点，共更新 60 次。用相同权重只放宽命令范围作为额外对照。在 MuJoCo 4.1.0 从站姿静止 1 s，给前进 6 s，再归零 2 s。取 2–7 s 实测前速中位数与各足支撑，停步取末 0.5 s 平面速度中位数。 [配置、起点、检查点与原始轨迹](https://github.com/Mtrya/go2-stride/releases/tag/go2-gait-speed-1p2-t4)

| 权重与指令（m/s） | 实测前速（m/s） | 两组独占对角支撑帧 | 双后足独占支撑帧 | 前左／前右／后左／后右落地次数 | 松键后速度（m/s） |
| --- | ---: | --- | ---: | --- | ---: |
| 冻结版 0.60 | 0.598 | 83／77 | 72 | 14／13／13／13 | 0.009 |
| 续训 60 次 0.60 | 0.655 | 105／104 | 32 | 14／14／13／14 | 0.022 |
| 冻结版 1.00 | 0.940 | 48／57 | 54 | 19／19／9／10 | 0.024 |
| 续训 60 次 1.00 | 0.980 | 98／91 | 0 | 13／14／14／13 | 0.025 |
| 续训 60 次 1.20 | 1.064 | 92／84 | 0 | 13／13／13／14 | 0.038 |

仅放宽冻结版的指令上限后，1.20 m/s 回放在稳定段前摔倒。续训版用同一条从 0.35 逐档升到 1.20、再降回 0.60 和停止的连续指令，六段末期实测前速为 0.387、0.650、0.981、1.071、0.654、−0.019 m/s，全程未摔倒。

中速两段录像均可见清楚的前后足摆动，续训版的后腿支撑和摆动切换更频繁，后足仍会短时贴近地面。高速侧面可见交替支撑更规律。原 1.00 m/s 录像中前足频繁补步，而续训版的前后足落地次数更接近。 [同指令 0.60 m/s 并排录像](https://github.com/Mtrya/go2-stride/releases/download/go2-gait-speed-1p2-t4/medium-gait-comparison.mp4) · [续训版 1.20 m/s 侧面录像](https://github.com/Mtrya/go2-stride/releases/download/go2-gait-speed-1p2-t4/stage1-1.20-side.mp4)

同一 Colab 运行时上，冻结版在 50 mm 原台阶的固定规程和此前录制的键盘规程都清障，时间分别为 7.40 和 6.40 s。续训第 60 次权重两条都未清障，原键盘路线中后足最远约 x = 1.24 m，末级前缘为 x = 1.43 m。该权重仍通过预留坡面、60 mm 障碍和踏面 0.27 m 的 50 mm 台阶变体。第 45 次权重通过原键盘台阶规程，清障耗时 7.18 s，实测高档前速 0.962 m/s。后续扩速候选须重验原台阶和变体，再决定是否更新默认权重。 [匹配指令的台阶轨迹和 0.27 m 变体](https://github.com/Mtrya/go2-stride/releases/download/go2-gait-speed-1p2-t4/stair-comparison.tar.gz)

复跑使用 [合并后的速度控制代码](https://github.com/Mtrya/go2-stride/commit/f7a520b717fad2c8a25b49f8c132baade1824cea) 与锁定依赖。解压发布的复现包，把原四布局权重放在当前目录的 `frozen-policy.pt`，然后运行下列命令。固定评估的 JSON 指令在结果包里，短录像使用评估入口的模拟和相机。

```bash
uv run --locked --extra genesis go2-genesis-train --device cuda \
  --config speed-1.20.toml --init-policy frozen-policy.pt --output speed-training
MUJOCO_GL=egl uv run --locked python film_gait.py \
  speed-training/policy-0060.pt 1.20 fast-side.mp4 --side
```

## 续训到 1.50 m/s

从前一轮第 60 次权重继续训练 60 次。沿用同一课程和随机种子，将平地纯前进锚点与控制上限均提高到 1.50 m/s。对照把前一轮权重直接用于扩大后的控制范围，未更新权重。

第 60 次的四档实测速度为 0.367、0.653、1.121 和 1.388 m/s。1.50 m/s 的稳定段，两组对角足各独占支撑 111 和 97 帧，双后足独占支撑 5 帧，四足各落地 14 次。侧视连续帧显示四足都有周期性腾摆，前后腿落地更均衡。升档至 1.50 m/s 后再降到 0.60 m/s 的同一段回放实测分别为 1.388 和 0.659 m/s，随后停稳且全程未摔倒。仅扩大前一轮权重的指令范围时，实测高档速度约 0.544 m/s。

在预留地形上，第 60 次权重通过坡面以及原键盘台阶规程。原台阶固定规程和 60 mm 障碍未清障，0.27 m 踏面变体于 8.64 s 四足清障但未到达终点。60 mm 障碍规程中最远机身 X 仅 1.35 m，最大横向偏移 0.04 m。后续在训练用的 25／45 mm 台阶和三个 55 mm 障碍布局上采集冻结版成功动作，以此检验能否补回越障表现。

## 保留台阶和障碍的四档控制

保留 1.50 m/s 平地锚点，从上一轮快跑权重用开发地形上的冻结版动作参考续训 45 次。参考来自 25／45 mm 台阶和 55 mm 障碍种子 103、151、271，各用 0.35 和 0.50 m/s。第 30 次重新通过预留障碍，第 45 次恢复固定台阶和踏面变体，两份都在 1.50 m/s 档达到 1.46 m/s 以上。以两份权重在开发场景上筛选线性参数插值，同分时优先取中速双后足支撑更少的检查点；该候选未通过原预留台阶与障碍。

发布版把同一 Genesis 关节控制下训练的四布局冻结版和恢复训练第 30 次 Actor 打包。前进指令至 0.35 m/s 使用冻结版，达到 0.60 m/s 使用快跑版，中间采用连续平滑插值。控制包只读取原有本体观测和指令。用 0.35、0.40、0.475、0.55 m/s 逐步上调时，实测为 0.409、0.444、0.496、0.551 m/s。继续执行三轴组合 (0.60, 0.10, 0.25)，实测为 (0.589, 0.065, 0.229)，全程无摔倒。

在真实 GLFW 窗口按住 W 逐档升速，四档实测中位数为 0.407、0.589、1.041、1.469 m/s。最高档按 Space 后平面速度降到 0.021 m/s。逐步复放实时键盘轨迹的三轴实测与原窗口记录一致。最高档斜视和侧视可见连续的对角换脚与完整摆动。中速并排录像仍可见低屈膝姿态，后足单独成对支撑从基线 72 帧降到 56 帧。 [中速对照](https://github.com/Mtrya/go2-stride/releases/download/go2-four-layout-running/running-medium-comparison.mp4) · [最高档斜视](https://github.com/Mtrya/go2-stride/releases/download/go2-four-layout-running/fast-oblique.mp4)

预留平地、10° 坡、原 50 mm 台阶、0.27 m 踏面变体和 60 mm 障碍均通过。原台阶固定／键盘规程分别在 7.40／6.40 s 四足清障，台阶变体 7.38 s，障碍 8.50 s。单列的平地满量组合规程仍能在约 2.44 s 触发摔倒，记录了持续发送的指令。 [控制包、四档键盘轨迹、原始录像与验证](https://github.com/Mtrya/go2-stride/releases/tag/go2-four-layout-running)

在桌面终端启动新版，按住 W 并按 1–4 选档。Shift 可临时给精确输入，Space 将指令归零。

```bash
uv run --locked python tools/demo.py --preset four-layout-run --split held-out
```

从 [已发布冻结版](https://github.com/Mtrya/go2-stride/releases/download/obstacle-layout-main-candidate-l4/policy-0060.pt) 和本次发布恢复训练目录里的第 30 次权重，可重新构建同一控制包。配方和参考动作随发布。将两份检查点分别命名为 `frozen-policy.pt` 和 `fast-policy.pt`，再运行下列命令。

```bash
uv run --locked python -m go2_stride.mujoco.policy --forward-speed \
  frozen-policy.pt fast-policy.pt running-policy.pt
```
