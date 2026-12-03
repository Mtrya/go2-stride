# 25–45 mm 台阶失效的独立复跑

[Issue #45](https://github.com/Mtrya/go2-stride/issues/45) 比较平衡采样第 150 次检查点在 25 mm、45 mm 台阶上的两种失效，并用停步组第 150 次检查点在同一 25 mm 台阶上的成功轨迹对照。判读同时看最后一级到平台的交界、机身终点和台后落差。三条回放均使用开发地形。

## 运行设置

从平衡采样归档取 `training/policy-0150.pt`，SHA-256 为 `905fb30e3d54d19b11977a431b18b70c7faaba803840145823c389e29e477f21`。从 T4 归档取 `training/pause/policy-0150.pt`，SHA-256 为 `4a61a307c9cba74c9edbcf37fad7f59b9b2bbce12f14cd3e4170a8e3a81a64fd`。种子 8589934599 和 8589934600 及场景参数取自平衡采样归档，对三组均使用同一个 `schedules/cross.json`。速度指令为停止 0.6 s、前进 0.5 m/s 持续 6.4 s、停止 1 s。 [平衡采样归档](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-balanced-commands) · [停步组权重](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-t4-pilot)

```bash
balanced=/path/to/rough-terrain-balanced-commands
t4=/path/to/rough-terrain-t4-pilot
scratch=$(mktemp -d)
for scene in stairs-1 stairs-2; do
  info="$balanced/scenes/$scene/terrain.json"
  jq .parameters "$info" > "$scratch/$scene-parameters.json"
  uv run --locked go2-mujoco-terrain stairs "$scratch/$scene" \
    --seed "$(jq -r .seed "$info")" --parameters "$scratch/$scene-parameters.json"
done
for case in balanced-25 balanced-45 pause-25; do
  weight="$balanced/training/policy-0150.pt"
  scene=stairs-1
  if [ "$case" = balanced-45 ]; then scene=stairs-2; fi
  if [ "$case" = pause-25 ]; then weight="$t4/training/pause/policy-0150.pt"; fi
  uv run --locked go2-mujoco-eval "$weight" --terrain-dir "$scratch/$scene" \
    --schedule "$balanced/schedules/cross.json" --track-obstacle-contact \
    --metrics-out "$scratch/$case.json" --trajectory-out "$scratch/$case-velocity.csv" \
    --foot-trajectory-out "$scratch/$case-feet.csv"
done
```

沿世界 +X，台阶分别从 0.65、0.89、1.13、1.37 m 起步。最后一级和平台接在 1.61 m，机身路线终点在 1.81 m，平台在 3.61 m 落回平地。25 mm 与 45 mm 是单级高度，平台远端落差分别为 0.10 m 和 0.18 m。四足清障要求每个球的后缘都超过 1.61 m。脚的接触为 20 ms 控制采样，接触标签为真实碰撞，接触物按球心位置与场景几何推断。首次接触生成地形由 2 ms 物理步记录。

## 回放结果

在 Ubuntu 上以 MuJoCo 4.1.0 和锁定依赖复跑，三组复现原归档的路线、清障和摔倒结果。足端触地时刻取控制采样。发布归档附 1,194 行按控制时刻对齐的机身与四足记录 `edge-aligned.csv`，其中带末级起点、平台起止和路线终点的 X 坐标。 [实际复跑 CI](https://github.com/Mtrya/go2-stride/actions/runs/47100867624) · [轨迹归档](https://github.com/Mtrya/go2-stride/releases/tag/stair-terminal-replay)

| 回放 | 首次地形接触 | 四足越过末级 | 机身到达 1.81 m | 结局 |
| --- | --- | --- | --- | --- |
| 平衡组 25 mm | 1.064 s，左前足 | 未达到 | 未达到 | 8.00 s 无摔倒，在末级附近停滞 |
| 平衡组 45 mm | 1.056 s，左前足 | 4.86 s | 4.90 s | 7.88 s 平台落差后摔倒 |
| 停步组 25 mm | 0.992 s，左前足 | 4.40 s | 4.48 s | 8.00 s 无摔倒 |

- **25 mm 平衡组。** 前足球均在 3.00 s 前越过 1.61 m，左后足在 4.06 s 越过。右后足球心全程最多到 1.363 m，当时仍有碰撞接触，球心在末级起点 1.37 m 前约 7 mm。机身约 3.9 s 开始减速，4.44 s 达到最远的 1.746 m，随后侧漂。其侧向位移始终在路线边界内。现有证据把最明显异常定位到右后足在最后一级上台阶段的前移与落脚。
- **45 mm 平衡组。** 机身 7.50 s 越过平台远端。右前足和左前足分别在 7.52 s、7.62 s 出现落差下方接触，此时两后足尚无下方接触。右后足在 7.68 s 仍有平台高度附近的支撑样本。接着机身倾角继续增大，7.88 s 的重力投影 Z 达 −0.469，触发摔倒判定。录像的 7.0–7.9 s 可见由前足先下落到机身俯倾的过程。 [45 mm 录像所在归档](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-balanced-commands)
- **25 mm 停步组。** 右后足在 4.32 s 已越过末级，左右后足分别在 7.36 s 与 7.46 s 出现平台下方接触，机身保持到回放结束。两组使用相同 25 mm 场景与指令，支持用末级后足进度区分停滞。

下一轮优先在同一 25 mm 场景记录右后足逐物理步的摆动高度、末级前缘接触对象和前向足端位移，区分摆动高度不足与较低高度时提前落脚。现有 CSV 的接触标记支持定位停滞阶段，无法单独区分这些动作原因。45 mm 的摔倒发生在已经完成登阶之后，可用保持前段几何和指令、只延长平台的对照验证落差的作用。 [主策略训练 #26](https://github.com/Mtrya/go2-stride/issues/26)

## 25 mm 末级右后足碰撞

[Issue #53](https://github.com/Mtrya/go2-stride/issues/53) 复用上文的 25 mm 地形、指令和两份权重。采样器在每个 2 ms 物理步把积分后的姿态复制到独立的 MuJoCo 数据，再计算右后足球心、世界碰撞对象、接触位置和有符号距离。每个对象取同一步分离距离最小的记录，接触判定为分离距离小于或等于零。末级前缘位于 x = 1.370 m，顶高 z = 0.100 m。足球半径为 0.022 m，因此球心达到 z = 0.122 m 时球底与顶面等高。

在同一 Ubuntu 进程中，两份权重各跑一次常规评估和一次带探针评估。机身 CSV、控制步四足 CSV 及摘要均逐字节一致。两份逐物理步 CSV 各有 4,000 行。 [对照 CI](https://github.com/Mtrya/go2-stride/actions/runs/47105037739) · [采样脚本及轨迹](https://github.com/Mtrya/go2-stride/releases/tag/right-rear-last-tread)

| 回放 | 右后足首次碰到末级 | 碰撞后的轨迹 |
| --- | --- | --- |
| 平衡组 | 3.098 s，球心 x = 1.349 m、z = 0.105 m，接触点靠近上沿 | 3.104 s 起同时接触相邻两级台阶。此后每个物理采样均记录末级接触，直至 8.00 s；球心最远到 1.364 m。 |
| 停步组 | 3.902 s，球心 x = 1.348 m、z = 0.095 m，接触点在立面 | 接触后继续向前和向上。3.946 s 球心越过前缘，3.962 s 脱离台阶接触时球心 z = 0.123 m。 |

平衡组右后足在 3.060 s 曾抬到 0.142 m，当时球心 x = 1.318 m。到首次碰撞时，球心已降低约 37 mm，且距前缘仍约 21 mm。成功对照也曾碰到立面，随后在 60 ms 内解除接触并继续前移。这两条回放表明，峰值高度和是否触碰前缘均不足以判断通过。更直接的信号是触边时的足端前移、抬升与接触是否解除。还需对照训练干预才能判断哪项改变可恢复通过。 [主策略训练 #26](https://github.com/Mtrya/go2-stride/issues/26)

## 接触细分与平台出口对照

[Issue #52](https://github.com/Mtrya/go2-stride/issues/52) 在同一 25 mm 场景用 MuJoCo 回调读取 2 ms 物理步的接触对象、球心和接触法向。记录的控制步机身轨迹与原归档逐字节一致。平衡组右后足在 3.098 s 接触末级立面时，球底高约 83 mm，踏面高 100 mm，球心仍在下移。停步组对照同样先碰到立面，随后球心抬升，3.94 s 后接触法向逐渐朝向踏面法向，并继续向前。两段轨迹的差异出现在接触后的抬升和前移，单看是否发生立面接触无法区分能否跨上去。

对 45 mm 回放只将平台沿前方加长 2 m，使用同一权重、初姿、路线终点和 8 s 指令。两段均在 4.86 s 四足清障，控制步轨迹从 7.14 s 开始分开。原场景于 7.88 s 摔倒，加长平台的场景 8.00 s 站立结束。这个对照把该权重在此时窗内的摔倒定位到平台出口附近。 [物理步接触、场景与原始回放](https://github.com/Mtrya/go2-stride/releases/tag/stair-terminal-replay)

Genesis 课程默认在机身到达 1.81 m 时结算，平台远端在 3.61 m。要让训练覆盖落地段，在训练 TOML 的 `[terrain]` 中设置 `stair_exit_clearance_m = 0.45`。此时按实际平台远端加 0.45 m 结算，本场景的新终点为 4.06 m。0.45 m 为这次入口验证所用的距离。MuJoCo 仍用原路线、四足清障和整段存活分别评估。落地段对训练效果的影响交由 #26 比较。
