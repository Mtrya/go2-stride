# 45 mm 台阶平台起点训练对照

[#101](https://github.com/Mtrya/go2-stride/issues/101) 检查在台阶课程中加入少量平台起点，能否采到前足落地后的后足支撑，并让确定性策略在常规地面起点和平台起点复现。先前的固定 Genesis 回放中，前足先在平台下方支撑，躯干触地时后足仍未取得支撑。Hoeller 等把特定地形阶段纳入课程，本实验据此为落地阶段保留环境名额。 [终止条件复核](stair-landing-termination.md) · [Hoeller 等 §IV-B.2](https://arxiv.org/html/2306.14874#S4.SS2.SSS2)

## 配对设置

两组从平衡指令的 `training/policy-0150.pt` 续训，SHA-256 为 `905fb30e3d54d19b11977a431b18b70c7faaba803840145823c389e29e477f21`。使用 Ubuntu CPU、Genesis 1.5.0、PyTorch 2.15.0+cu132、锁定依赖和种子 1。每组运行 48 个环境、24 步 rollout 和 60 次 PPO 更新，共 69,120 条转移，保存第 30 和 60 次的权重。两组均以 0.34 m/s 训练非平地路线，台阶结算线同为 x = 4.36 m。 [源权重](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-balanced-commands) · [后台执行与校验](https://github.com/Mtrya/go2-stride/actions/runs/47141594143)

训练 TOML 中的 `terrain.stair_platform_start_fraction` 默认取 0。开启时要求 `stair_exit_clearance_m > 0`，按台阶环境名额计算比例并向下取整。测试组比例 0.25，8 个台阶环境中保留 6 个原地面起点，另 2 个固定从最高级平台起步。平台组复位时机身 x = 2.86 m，z 在站姿高度上加平台高 0.18 m，台阶指令仍通过原课程分配。这组回合在 `terrain.stair_platform` 单独计数，地面组沿用升降级。其余配置两组相同。

Genesis 在每个 20 ms 控制步的复位前采样。足端球后缘越过平台远端 x = 3.61 m、球底不高于 0.03 m、足端竖向净力大于 1 N 时记为下方支撑。MuJoCo 4.1.0 的开发台阶用相同几何位置判据，支撑取碰撞几何的外部接触。两种起点各先保持 0.60 s 零指令，再给 0.34 m/s，最多运行 13 s。头部朝向与站姿固定，动作取 Actor 均值。评估保留四足支撑、结算、摔倒和轨迹中的出侧界时刻。

从实验提交 [b8bb66c](https://github.com/Mtrya/go2-stride/commit/b8bb66ce5ac0148cbca0601bf2ee3864f580e954) 复跑。将发布包解到 `archive`，另外下载源权重。第一个输出目录须尚不存在，第二个目录供生成 MuJoCo 场景。

```bash
source=/path/to/rough-terrain-balanced-commands/training/policy-0150.pt
archive=/path/to/stair-platform-pilot
scratch=$(mktemp -d)
uv run --locked --extra genesis python "$archive/run.py" "$source" \
  "$archive/platform.toml" "$scratch/result" "$scratch"
```

## 结果

两组完成全预算。地面起跑的 12／25／45 mm 台阶在 Genesis 课程中累计通过数分别为对照组 10／4／0、平台组 11／1／0。专用平台环境结束 32 回合，另有两个未结束回合。32 个结束回合均观察到双前足下方支撑，其中 3 个同时取得双后足下方支撑且越过结算线。三个成功回合结束于第 41、44 和 50 次更新的采样阶段，双后足首次支撑都在回合开始后 1.78–1.98 s 内。平台组其余 29 个结束回合未观察到后足下方支撑。统计来自 PPO 随机采样。

确定性 MuJoCo 回放均为有限数值。表中距离为最大机身 x，双后足一栏要求两只脚都取得平台下方支撑。

| 权重 | 地面起跑最远 x | 地面起跑结局 | 平台起跑最远 x | 平台起跑双后足 |
| --- | ---: | --- | ---: | --- |
| 源权重 | 0.905 m | 13 s 未过线 | 4.059 m | 无 |
| 对照 30 | 4.365 m | 四足支撑后越线 | 3.988 m | 无 |
| 对照 60 | 0.961 m | 失稳 | 3.820 m | 无 |
| 平台 30 | 3.037 m | 出侧界后失稳 | 3.776 m | 无 |
| 平台 60 | 3.495 m | 出侧界后失稳 | 3.781 m | 无 |

对照组第 30 次权重从地面起跑，左、右后足分别于 8.44 和 8.50 s 在下方支撑，8.94 s 在侧界内越过结算线。该段持续前向指令，覆盖到过线为止。其余四条地面起跑均未达到结算线。五条平台起跑均在两只前足下方支撑后失稳，未观察到任一后足的下方支撑。

## 取舍

定向起点让 Genesis 采到了三个完整落地回合，当前训练预算下仍未形成可在确定性 MuJoCo 平台回放复现的策略。保留可选起点方便采样与诊断。对照第 30 次权重可用作从地面跨越并落地的轨迹对照，其能力在第 60 次回放中已丢失。这里只评估了一个种子和固定开发条件，后续主训练需要单独检查是否稳定保留地面越障与遥控能力。 [完整配置、权重、训练日志和回放](https://github.com/Mtrya/go2-stride/releases/tag/stair-platform-training-pilot-cpu) · [主训练 #26](https://github.com/Mtrya/go2-stride/issues/26)
