# 三轴指令与开发粗地形的联合 PPO

[#275](https://github.com/Mtrya/go2-stride/issues/275) 从零训练一份逐帧本体策略，检验同一权重能否兼顾有符号的三轴跟踪、换向停步与开发地形清障。平地训练 [#182](scaled-flat-three-axis-gpu.md) 为单轴和组合指令提供了采样起点，[#189](scaled-flat-stance-duration.md) 在 0.3 权重的连续支撑惩罚下改善了指定拖地足的摆动，同时暴露了停步退化。联合训练期间同时记录运动段、停步段和逐足轨迹。 [主交付目标](../../GOAL.md)

## 训练与回放

使用 [f08059e](https://github.com/Mtrya/go2-stride/commit/f08059e78a5cf7b3e77cb140476f87b0f10a5b02) 的 [训练配置](../../configs/rough-terrain-joint-ppo.toml)，Colab Tesla T4，Python 3.13.16，Genesis 1.5.0，PyTorch 2.15.0+cu132。Actor 为 45 维本体输入、三层 MLP（512、256、128），Critic 另接机身线速度及 12 个高度采样，两端启用显式缩放及运行均值方差。种子 1，1024 环境，每次收集 24 步，每 100 次更新保存权重。640 个平地环境每 2 秒采样指令，其中 8% 的采样概率分配给零指令。坡面、台阶和障碍各占 128 个环境，各有三级难度并按路线表现升降级，前进指令为 0.50 m/s，中途停 1 秒。 [地形课程依据](https://arxiv.org/html/2109.11978#S3.SS1)

MuJoCo 4.1.0 平地组沿用 #182 的 10 条序列。运动段后半窗的三轴绝对误差中位数须在原阈值内，且每足至少完成两次摆动。零指令段后半窗的平面速度中位数须 ≤0.08 m/s、绝对偏航角速度中位数须 ≤0.10 rad/s。开发地形组沿用 `eval_terrain_candidate.py` 的 10 条序列（种子 103），记录路线通过率、跌倒、三轴 RMSE、四足清障时间与出侧界时间。路线判据检查机身是否在首次出侧界前到达终点。清障取四足球体后缘同时越过末端的第一帧。末段停步使用与平地相同的速度阈值作为补充诊断。预留场景由 [#27](https://github.com/Mtrya/go2-stride/issues/27) 独立验收。

在上述提交的仓库根目录运行下列命令。使用 `--iterations 3 --output "$run/smoke"` 可先检查完整环境数下的 GPU 训练和 MuJoCo 加载。

```bash
run=$(mktemp -d)
uv run --locked --extra genesis go2-genesis-train --device cuda \
  --config configs/rough-terrain-joint-ppo.toml --output "$run/train"

for update in 0100 0300 0600 1000; do
  checkpoint="$run/train/policy-$update.pt"
  uv run --locked python -c 'from pathlib import Path; from sys import argv; from tools.run_scaled_flat_ppo import score; score(Path(argv[1]), Path(argv[2]), "all", False)' \
    "$checkpoint" "$run/flat-$update"
  uv run --locked python tools/eval_terrain_candidate.py "$checkpoint" "$run/terrain-$update"
done
```

## 结果

试跑完成 3 次 PPO 更新和 73,728 条转移。普通 `go2-mujoco-eval` 入口直接加载该权重，500/500 控制步数值有限，无跌倒。

| PPO 更新 | 平地路线 | 平地运动段 | 平地停步段 | 开发地形路线 |
| --- | ---: | ---: | ---: | ---: |
| 100 | 0/10 | 2/12 | 15/22 | 8/10 |
| 300 | 0/10 | 4/12 | 6/22 | 1/10 |
| 600 | 0/10 | 4/12 | 12/22 | 1/10 |

第 100 次更新的 45 mm 台阶和 55 mm 障碍均未到达终点或四足清障。30 mm 障碍在 6.28 s 达到机身终点，6.50 s 出侧界，6.58 s 才四足清障。平地后退与双向纯转接近静止，右移的最少完整摆动数为 0。四足轨迹复算了清障时刻，速度 CSV 复算了路线终点、侧界、跟踪误差和平地分段判定。 [阶段记录](https://github.com/Mtrya/go2-stride/issues/275#issuecomment-7436773370)

第 300 次更新保住了前进和前进组合。后退实测 −0.648 m/s，最少完整摆动仍为 1。右纯转实测偏航 −0.005 rad/s，开场零指令仍有 −0.117 rad/s 偏航。三个障碍场景在 3.62–3.70 s 出侧界，在 8.84–8.90 s 四足超过末块的纵向坐标。出界前的 1.40–3.60 s 直行段内，三个场景的实测偏航中位数均为负（−0.126 至 −0.108 rad/s），机身横向速度中位数为 −0.014 至 −0.013 m/s。4° 坡在同期也累积约 −0.35 m 的世界坐标侧移。8° 坡及 25／45 mm 台阶回放均摔倒。 [分段复核](https://github.com/Mtrya/go2-stride/issues/275#issuecomment-7436840123)

第 600 次更新的开发场景有 9/10 达到末段停步阈值，较第 300 次的 0/10 改善。九个非平地场景均先出侧界，三个障碍场景在 3.48–3.52 s 出界且始终未清障。25 mm 台阶是唯一检测到跌倒的场景。平地开场仍有 −0.132 rad/s 偏航，纯右转实测 −0.004 rad/s。

在第 600 次权重的 30 和 55 mm 障碍回放中，将常规序列的直行段由 0.34 m/s 改为训练速度 0.50 m/s。复跑时从场景的 `regular.json` 修改该段 `vx_m_s`，通过 `go2-mujoco-eval --schedule` 加载；其余指令、场景和时长相同。30 mm 场景从 3.52 s 出侧界提前至 3.04 s，55 mm 从 3.48 s 提前至 3.00 s。更快时两条路线都在出侧界约 3 s 后越过末块，路线均未完成。当前权重要恢复障碍通行，需改善直行段的横向路线保持。

### 第 300 次权重的平地双模拟器复跑

复用 [#130 的同姿态回放](scaled-flat-simulator-replay.md)，将指令补到前后、左右和双向纯转。Genesis 足端摩擦倍率固定为 1，两个模拟器均使用同一策略确定性推理。每条运动路线为 1 s 零指令、6 s 单轴指令、1 s 零指令。另跑 8 s 全零指令和 8 s 固定名义关节目标。两端初始 Actor 观测逐项一致，16 条回放各 400 步，无跌倒。

| 指令和统计窗口 | Genesis 实测偏航（rad/s） | MuJoCo 实测偏航（rad/s） |
| --- | ---: | ---: |
| 开场零指令，0.5–1 s | −0.112 | −0.117 |
| 全程零指令，4–7 s | −0.154 | −0.127 |
| +0.50 m/s 前进，4–7 s | −0.116 | −0.068 |
| −0.40 rad/s 纯右转，4–7 s | −0.375 | −0.005 |
| 固定名义关节目标，4–7 s | <0.001（绝对值） | <0.001（绝对值） |

开场及前进偏航在训练模拟器已出现，固定站姿目标在两端都几乎无偏航。纯右转在训练模拟器有持续转动，转到 MuJoCo 后几乎停滞。第 300 次权重因此同时暴露出策略零偏航跟踪误差与纯右转迁移缺口。各窗口中位数均由配对原始轨迹复算。 [双端复核结果](https://github.com/Mtrya/go2-stride/issues/275#issuecomment-7436930534)
