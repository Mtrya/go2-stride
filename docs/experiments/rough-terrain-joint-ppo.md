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

for update in 0100 0200 0300 0400 0500 0600 0700 0800 0900 1000; do
  checkpoint="$run/train/policy-$update.pt"
  uv run --locked python -c 'from pathlib import Path; from sys import argv; from tools.run_scaled_flat_ppo import score; score(Path(argv[1]), Path(argv[2]), "all", False)' \
    "$checkpoint" "$run/flat-$update"
  uv run --locked python tools/eval_terrain_candidate.py "$checkpoint" "$run/terrain-$update"
done
```

## 结果

试跑完成 3 次 PPO 更新和 73,728 条转移。普通 `go2-mujoco-eval` 入口直接加载该权重，500/500 控制步数值有限，无跌倒。

正式训练完成 1,000 次更新，共 24,576,000 条转移，训练循环耗时 1,782.1 s。日志包含每次更新的指令计数、训练误差和课程升降级统计。全程零指令样本占 11.36%，包含粗地形中途停步。十份权重各完成一轮平地和开发地形复跑。 [权重、训练日志、轨迹与录像](https://github.com/Mtrya/go2-stride/releases/tag/joint-terrain-ppo-t4)

| PPO 更新 | 平地路线 | 平地运动段 | 平地停步段 | 开发地形路线 |
| --- | ---: | ---: | ---: | ---: |
| 100 | 0/10 | 2/12 | 15/22 | 8/10 |
| 200 | 1/10 | 4/12 | 12/22 | 6/10 |
| 300 | 0/10 | 4/12 | 6/22 | 1/10 |
| 400 | 0/10 | 4/12 | 0/22 | 1/10 |
| 500 | 0/10 | 8/12 | 10/22 | 1/10 |
| 600 | 0/10 | 4/12 | 12/22 | 1/10 |
| 700 | 4/10 | 5/12 | 22/22 | 5/10 |
| 800 | 7/10 | 9/12 | 22/22 | 2/10 |
| 900 | 5/10 | 6/12 | 22/22 | 5/10 |
| 1000 | 5/10 | 7/12 | 22/22 | 1/10 |

第 100 次更新的 45 mm 台阶和 55 mm 障碍均未到达终点或四足清障。30 mm 障碍在 6.28 s 达到机身终点，6.50 s 出侧界，6.58 s 才四足清障。平地后退与双向纯转接近静止，右移的最少完整摆动数为 0。四足轨迹复算了清障时刻，速度 CSV 复算了路线终点、侧界、跟踪误差和平地分段判定。 [阶段记录](https://github.com/Mtrya/go2-stride/issues/275#issuecomment-7436773370)

第 300 次更新保住了前进和前进组合。后退实测 −0.648 m/s，最少完整摆动仍为 1。右纯转实测偏航 −0.005 rad/s，开场零指令仍有 −0.117 rad/s 偏航。三个障碍场景在 3.62–3.70 s 出侧界，在 8.84–8.90 s 四足超过末块的纵向坐标。出界前的 1.40–3.60 s 直行段内，三个场景的实测偏航中位数均为负（−0.126 至 −0.108 rad/s），机身横向速度中位数为 −0.014 至 −0.013 m/s。4° 坡在同期也累积约 −0.35 m 的世界坐标侧移。8° 坡及 25／45 mm 台阶回放均摔倒。 [分段复核](https://github.com/Mtrya/go2-stride/issues/275#issuecomment-7436840123)

第 600 次更新的开发场景有 9/10 达到末段停步阈值，较第 300 次的 0/10 改善。九个非平地场景均先出侧界，三个障碍场景在 3.48–3.52 s 出界且始终未清障。25 mm 台阶是唯一检测到跌倒的场景。平地开场仍有 −0.132 rad/s 偏航，纯右转实测 −0.004 rad/s。

在第 600 次权重的 30 和 55 mm 障碍回放中，将常规序列的直行段由 0.34 m/s 改为训练速度 0.50 m/s。复跑时从场景的 `regular.json` 修改该段 `vx_m_s`，通过 `go2-mujoco-eval --schedule` 加载；其余指令、场景和时长相同。30 mm 场景从 3.52 s 出侧界提前至 3.04 s，55 mm 从 3.48 s 提前至 3.00 s。更快时两条路线都在出侧界约 3 s 后越过末块，路线均未完成。当前权重要恢复障碍通行，需改善直行段的横向路线保持。

第 800 次权重的四个平移方向和两个组合路线均通过，两个纯转向段仍未通过。第 900 次权重在侧界内通过 45 mm 台阶和 55 mm 障碍，四足清障分别在 6.88 s 和 9.66 s，两条路线末段均停稳。第 200 次权重的 55 mm 障碍按基础路线判据计为通过，机身到达终点、出侧界和四足清障分别发生在 8.64、8.80 和 9.10 s。第 1,000 次权重保留了 22/22 段平地停步，开场偏航中位数从第 600 次的 −0.132 降到 −0.060 rad/s，纯左右转实测约 +0.024／−0.013 rad/s，且四足摆动不足。十份权重的平地分段、开发路线、逐轴 RMSE 及四足清障时刻已从原始 CSV 复算。

### 第 300 次权重的平地双模拟器复跑

复用 [#130 的同姿态回放](scaled-flat-simulator-replay.md)，将指令补到前后、左右和双向纯转。Genesis 足端摩擦倍率固定为 1，两个模拟器均使用同一策略确定性推理。每条运动路线为 1 s 零指令、6 s 单轴指令、1 s 零指令。另跑 8 s 全零指令和 8 s 固定名义关节目标。两端初始 Actor 观测逐项一致，16 条回放各 400 步，无跌倒。

| 指令和统计窗口 | Genesis 实测偏航（rad/s） | MuJoCo 实测偏航（rad/s） |
| --- | ---: | ---: |
| 开场零指令，0.5–1 s | −0.112 | −0.117 |
| 全程零指令，4–7 s | −0.154 | −0.127 |
| +0.50 m/s 前进，4–7 s | −0.116 | −0.068 |
| −0.40 rad/s 纯右转，4–7 s | −0.375 | −0.005 |
| 固定名义关节目标，4–7 s | <0.001（绝对值） | <0.001（绝对值） |

开场及前进偏航在训练模拟器已出现，固定站姿目标在两端都几乎无偏航。纯右转指令在 1.00 s 接入，下一采样时刻两端偏航速度均达到约 −0.57 rad/s。到 3.00 s，Genesis 仍为 −0.477 rad/s，MuJoCo 已降至 −0.030 rad/s。后续诊断可对齐接令后两秒的关节目标和触地状态，检查持续转动从何处开始丢失。各窗口中位数均由配对原始轨迹复算。 [双端复核结果](https://github.com/Mtrya/go2-stride/issues/275#issuecomment-7436930534)

### 第 400 与 900 次权重的纯转向复跑

[#280](https://github.com/Mtrya/go2-stride/issues/280) 复用第 300 次的双端平地回放。第 400 次和第 900 次权重分别使用 ±0.40 rad/s 纯转，1 s 静止、6 s 转向、1 s 归零。另跑全程零指令与固定名义关节目标。两端使用名义摩擦、20 ms 控制步和确定性推理。各路线的初始 Actor 观测逐项相同。Colab CPU 上，Genesis 1.5.0 和 MuJoCo 4.1.0 的 16 条回放各完成 400 步，均无跌倒。 [原训练权重](https://github.com/Mtrya/go2-stride/releases/tag/joint-terrain-ppo-t4) · [回放代码基线](https://github.com/Mtrya/go2-stride/commit/a1eb1898dc363a88375d3a381c28af2b54542f21)

表中偏航是 4–7 s 的中位数，完整摆动取整个 6 s 指令段，足端顺序为左前、右前、左后、右后。Genesis 以足连杆垂直接触力超过 1 N 判为支撑，MuJoCo 使用足端球形碰撞体与外部几何的接触。两端分别用各自的接触信号统计连续支撑期间的足端球心水平速度。

| 权重和指令 | Genesis 偏航（rad/s） | MuJoCo 偏航（rad/s） | Genesis 完整摆动次数 | MuJoCo 完整摆动次数 |
| --- | ---: | ---: | --- | --- |
| 400 左转 | +0.134 | +0.245 | 6／29／0／1 | 37／0／0／38 |
| 400 右转 | −0.005 | −0.306 | 0／0／0／0 | 38／0／0／37 |
| 900 左转 | +0.321 | +0.313 | 26／7／0／19 | 28／0／0／24 |
| 900 右转 | −0.008 | −0.010 | 0／0／0／0 | 0／0／0／1 |

第 900 次右转接令后两端都产生转动，1.00–1.24 s 的偏航中位数为 −0.559 和 −0.541 rad/s，2–3 s 已降至 −0.048 和 −0.043 rad/s。2–3 s 内两端 12 关节目标的逐帧 RMS 差中位数为 0.028 rad，右前腿目标对实际的相应误差为 0.207 和 0.208 rad。两端右前和左后全程保持支撑，左前全程无接触。固定名义站姿的对照四足全程保持接触，两端偏航接近零。

第 400 次右转在 Genesis 同样衰减到近零。MuJoCo 在 1.5–2 s 转慢，随后恢复到稳定的 −0.306 rad/s，右前和左后全程支撑，右后在连续支撑内的足端球心水平滑速中位数为 0.241 m/s。此时两端 4–7 s 的目标差中位数为 0.189 rad。结合第 300 次在 MuJoCo 失去右转、第 400 次在 MuJoCo 恢复右转以及第 900 次两端停转，迁移差异随权重而变。第 900 次的缺口已在 Genesis 复现，且两端左转均有足缺摆。后续先检验训练端能否产生两向都换脚的转向，再用配对回放核对迁移。 [双端轨迹、代码与独立复算](https://github.com/Mtrya/go2-stride/releases/tag/paired-yaw-replay)

从代码基线的仓库根目录运行。`weights` 用联合训练归档中的 `joint-training` 目录，`archive` 指向解包后的配对回放归档。

```bash
archive=/path/to/paired-yaw-replay
weights=/path/to/joint-training
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --locked --extra genesis python \
  "$archive/paired_yaw.py" "$weights" yaw-output
python /path/to/audit_yaw.py yaw-output
```

### 同布局的 55 mm 障碍双模拟器复跑

[#279](https://github.com/Mtrya/go2-stride/issues/279) 在同一开发障碍布局（种子 103）比较第 900 次与第 1,000 次权重。基于 [a76d8b2](https://github.com/Mtrya/go2-stride/commit/a76d8b21455ad483f220328d7bbb1d22224b04f5)，在 Colab CPU 用 Python 3.13.18、Genesis 1.5.0 和 MuJoCo 4.1.0。两端核对障碍位置和尺寸、2.25 m 终点和 ±0.35 m 侧界，固定名义足端摩擦、初姿和 20 ms 控制步，用确定性推理。Genesis 沿用训练建场和关节 PD，回放保留课程过线或出界后的物理轨迹。两套指令分别是原常规序列和 0.50 m/s 前进、在 2.00–3.00 s 暂停的训练式序列。均使用 10.62 s 时窗。用清障和出侧界的先后顺序比较长回放。 [Dao 与 Fern 的配对状态比较](https://arxiv.org/html/2604.11090#S3)

把[配对脚本与轨迹](https://github.com/Mtrya/go2-stride/releases/tag/paired-obstacle-replay)和[两份训练权重](https://github.com/Mtrya/go2-stride/releases/tag/joint-terrain-ppo-t4)分别解包。从仓库根目录运行。

```bash
uv run --locked --extra genesis python /path/to/paired_obstacle_replay.py \
  /path/to/joint-training /path/to/new-output
```

两端初始 Actor 观测逐项相同。八条回放各跑满 531 步，均无跌倒。表中时刻单位为秒，依次是第一次出侧界、机身到达终点、四足清障，`—` 表示该事件未发生。通行要求机身到达终点及四足清障均发生在首次出侧界之前。

| 权重 | 指令 | Genesis 出界／终点／清障 | MuJoCo 出界／终点／清障 |
| --- | --- | --- | --- |
| 900 | 常规 | 5.32／8.38／8.50 | **—／8.94／9.02** |
| 900 | 训练式 | **7.92／5.48／5.72** | **—／5.62／5.84** |
| 1000 | 常规 | —／9.34／— | 5.38／—／— |
| 1000 | 训练式 | 5.52／5.48／5.70 | **—／5.64／5.74** |

常规指令下，第 1,000 次权重在 Genesis 到达机身终点但未清障，在 MuJoCo 则先出界。训练式指令在 MuJoCo 恢复了第 1,000 次权重的通行。Genesis 在同一训练式指令下从第 900 次的侧界内通过退化为第 1,000 次的清障前出界。这次回退随指令和模拟器变化。 [八条原始回放及复算文件](https://github.com/Mtrya/go2-stride/releases/tag/paired-obstacle-replay)

在 MuJoCo 对第 1,000 次权重分别只替换两套序列的巡航速度。常规序列从 0.34 提到 0.50 m/s 后，6.20 s 四足清障且全程留在侧界内，最大侧偏从 0.396 m 降到 0.159 m。训练式序列从 0.50 降到 0.34 m/s 后，7.12 s 先出侧界，8.90 s 才四足清障。该权重在两套时序下都呈现了 0.50 m/s 通过、0.34 m/s 失败。在同一 CPU 环境用前次单线程 MuJoCo CLI 复跑常规序列，两份权重的通过判定均复现。第 900 次清障时间本轮为 9.02 s，前次为 9.66 s。 [巡航速度对照、复跑指令及轨迹](https://github.com/Mtrya/go2-stride/releases/tag/paired-obstacle-replay)

复跑速度对照时，向 `go2-mujoco-eval` 传入第 1,000 次权重，以 `--terrain-dir` 使用上一步生成的 `scene`，用 `--schedule` 读取归档中 `validation/regular-cruise-050-schedule.json` 或 `validation/training-pause-cruise-034-schedule.json`。两条对照与各自的基线保持同样的场景、时序和种子。

### 障碍课程的双速度对照

[#281](https://github.com/Mtrya/go2-stride/issues/281) 检验把 0.34 m/s 加入障碍课能否改善低速通行，同时维持 0.50 m/s 通行、平地走停和高台阶表现。两组均从联合训练第 900 次的同一权重出发，在 Colab T4 上用种子 1 训练 1,024 个环境，每轮采样 24 步并更新，共 200 轮。对照组的障碍环境统一使用 0.50 m/s，混合组将障碍环境按索引均分为 0.34 和 0.50 m/s。其他地形、暂停时序、奖励和训练参数一致。两组在不同 T4 实例上运行，均使用 Genesis 1.5.0 和 PyTorch 2.15.0+cu132。五份权重在同一实例用 MuJoCo 4.1.0 回放。 [起始权重](https://github.com/Mtrya/go2-stride/releases/tag/joint-terrain-ppo-t4) · [训练代码 f4a0c29](https://github.com/Mtrya/go2-stride/commit/f4a0c29b0b8e2ee30392368d039ad738ce5586fe)

用同一个 MuJoCo 评估入口回放起始权重及两组第 100 和 200 轮的权重。30 和 55 mm 障碍各用常规 0.34 m/s 和仅替换巡航段的 0.50 m/s，沿用开发集布局、侧界、终点和停步时序。障碍通行要求机身到达终点及四足清障均先于首次出侧界，末段停步单独按水平速度中位数 ≤0.08 m/s、绝对偏航速度中位数 ≤0.10 rad/s 计。一起回归平地单轴、组合与走停，以及 45 mm 台阶。

两组各记录 4,915,200 条转移。固定组有 507,918 个 0.50 m/s 障碍巡航样本，混合组有 271,397 个 0.34 m/s 和 253,769 个 0.50 m/s 样本。Genesis 训练中，混合组在 55 mm 级别低速过线 363 次，失败 52 次，其中 45 次出界。该计数来自在线课程的机身过线条件。下表的 MuJoCo 障碍判据同时要求四足清障，数据均由逐帧轨迹复算。

| 权重 | 55 mm 低速 | 55 mm 高速 | 45 mm 台阶 | 开发地形 | 平地全路线 | 平地停步段 |
| --- | --- | --- | --- | --- | --- | --- |
| 起始 | 9.66 s 清障 | 6.30 s 清障 | 通过 | 5/10 | 5/10 | 22/22 |
| 固定 100 | 未到终点 | 6.06 s 清障 | 通过 | 7/10 | 5/10 | 22/22 |
| 固定 200 | 到终点、未清障 | 5.26 s 出界 | 跌倒 | 4/10 | 8/10 | 22/22 |
| 混合 100 | 4.32 s 出界 | 6.24 s 清障 | 通过 | 2/10 | 4/10 | 21/22 |
| 混合 200 | 4.60 s 出界 | 5.96 s 清障 | 跌倒 | 3/10 | 7/10 | 22/22 |

五份权重在两档 30 mm 障碍回放中均先出界，在全部 20 条障碍回放的末段均停稳。混合 200 在 55 mm 低速回放中于 8.72 s 完成四足清障，已比首次出界晚 4.12 s。同期高速回放留在侧界内。混合组增加低速暴露后，两份同期权重保留了高速通行，低速通行仍从起始权重的通过退化为出界。平地左右纯转也仍未通过。现有对照支持保留起始权重作高台阶和高障碍参照，并结束这次固定比例的续训比较。 [配置、权重、日志、原始轨迹与复算](https://github.com/Mtrya/go2-stride/releases/tag/obstacle-speed-curriculum-t4)

从训练代码对应的仓库根目录运行。`comparison` 指向解包后的对照归档目录，`initial` 指向联合训练归档中的第 900 次权重。回放时可换成起始权重或归档中的任一同期权重。

```bash
comparison=/path/to/extracted-comparison
initial=/path/to/joint-training/policy-0900.pt
for arm in fixed-speed mixed-speed; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked --extra genesis go2-genesis-train \
    --device cuda --config "$comparison/$arm.toml" --init-policy "$initial" \
    --iterations 200 --output "out-$arm"
done
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYTHONPATH="$PWD/tools" \
  uv run --locked python "$comparison/tools/obstacle_speed_screen.py" \
  out-mixed-speed/policy-0200.pt replay-mixed-speed-0200
```

## 取舍

这一配方在单种子、1,000 次更新内分别得到了较完整的平地走停能力和困难地形通过记录，十个检查点中仍缺同时满足两套判据的权重。保留第 800 次作为平地参照，第 900 次作为高台阶与高障碍参照。双速度续训复盘显示，固定 200 通过 8/10 条平地全路线，为这批联合 PPO 权重的最高值。固定 200 丢失两档 55 mm 清障与 45 mm 台阶。混合 200 保有 55 mm 高速清障，低速出界且高台阶跌倒。继续定位两向纯转未形成完整摆动的原因，正式独立验收等待候选权重冻结。 [纯转向诊断](https://github.com/Mtrya/go2-stride/issues/280) [主策略工单](https://github.com/Mtrya/go2-stride/issues/275) · [独立验收](https://github.com/Mtrya/go2-stride/issues/27)
