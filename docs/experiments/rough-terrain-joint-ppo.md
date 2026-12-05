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

### 纯转向持续支撑惩罚

[#285](https://github.com/Mtrya/go2-stride/issues/285) 检验逐足过长支撑惩罚能否恢复左右原地转向中的换脚。两组从第 900 次联合 PPO 权重出发，沿用上一节的固定障碍速度配置。前后与横向指令均为零、偏航指令绝对值 ≥0.30 rad/s 时，两组都按方向统计平地纯转采样步数及每足超过 0.35 s 的支撑步数。实验组沿用横移的惩罚权重 0.3 和超时量上限 0.5 s，纯转支撑单独计时。控制组只记录纯转统计。两组均在 Colab T4 上用种子 1、1,024 环境和 24 步展开续训 200 轮。控制组的两份同期权重与 #281 固定组中对应文件的 SHA-256 相同。 [训练代码](https://github.com/Mtrya/go2-stride/commit/ecc75c75696d8c0fcdb1a0ea287839891b6fbd45) · [双端纯转诊断](https://github.com/Mtrya/go2-stride/releases/tag/paired-yaw-replay)

用两端匹配的初始姿态和 ±0.40 rad/s 指令回放起始权重及两个同期检查点。转向通过沿用平地判据，运动段后半窗的三轴绝对误差中位数须分别不超过 0.10 m/s、0.10 m/s、0.20 rad/s，整段每足至少完成两次摆动。另按原口径回归 MuJoCo 的平地走停、组合及开发地形。接触与滑移计算沿用纯转向双端诊断。

两组各完成 4,915,200 条转移。训练期按该方向的纯转指令步数归一后，右前、左后在左转时的长支撑比例由 13.93%／30.96% 降为 12.38%／26.86%，右转时由 12.91%／30.09% 降为 11.42%／28.54%。两个训练臂在左转均记录 127,800 个合格采样步，右转分别为 117,400 和 117,900 步。

五份权重在两个模拟器的 20 条纯转回放均跑满，初始 Actor 观测逐项相同。表中偏航单位为 rad/s，取 4–7 s 的实测中位数。开发地形要求机身过线和四足清障均先于首次出侧界，按常规速度评价。

| 权重 | Genesis 左／右转 | MuJoCo 左／右转 | 平地全路线 | 开发地形 | 45 mm 台阶 | 55 mm 障碍 |
| --- | --- | --- | ---: | ---: | --- | --- |
| 起始 | +0.322／−0.008 | +0.313／−0.010 | 5/10 | 5/10 | 通过 | 通过 |
| 控制 100 | +0.298／−0.027 | +0.283／−0.027 | 5/10 | 7/10 | 通过 | 未到终点 |
| 控制 200 | +0.283／−0.020 | +0.267／−0.024 | 8/10 | 4/10 | 跌倒 | 未清障 |
| 惩罚 100 | +0.259／−0.014 | +0.265／−0.018 | 4/10 | 1/10 | 跌倒 | 未到终点 |
| 惩罚 200 | +0.245／−0.025 | +0.242／−0.026 | 5/10 | 5/10 | 通过 | 未到终点 |

五份权重各自的 22 个平地零指令段均停稳。惩罚 200 的 MuJoCo 左转右前足由控制组的 0 次摆动增加到 2 次，左后足仍保持接触 6 s。Genesis 中左后足有 1 次完整摆动。两端右转仍为四足 0 次完整摆动，右前和左后保持接触 6 s。该配方降低了训练时的长支撑比例，固定右转回放仍停滞，且复杂地形未保住起始权重的高障碍。基于当前单种子对照，结束这一惩罚配方，优先检查静止与已起步时切入纯转是否产生不同的持续转向。 [配置、权重、双端轨迹和独立复算](https://github.com/Mtrya/go2-stride/releases/tag/pure-yaw-stance-t4)

从训练代码对应的仓库根目录复跑。`archive` 指向解包后的实验归档，`initial` 指向联合训练归档中的第 900 次权重。将回放用的权重替换为初始权重、同期训练结果或归档中的相同文件即可复测。

```bash
archive=/path/to/extracted-comparison
initial=/path/to/joint-training/policy-0900.pt
for arm in existing yaw-stance; do
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --locked --extra genesis go2-genesis-train \
    --device cuda --config "$archive/$arm.toml" --init-policy "$initial" \
    --iterations 200 --output "out-$arm"
done
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH="$PWD/tools" \
  uv run --locked --extra genesis python "$archive/screen.py" mujoco-screen \
  out-yaw-stance/policy-0200.pt
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --locked --extra genesis python \
  "$archive/paired_turns.py" paired-replay out-yaw-stance/policy-0200.pt
```

### 从不同支撑状态切入纯转向

[#287](https://github.com/Mtrya/go2-stride/issues/287) 对比原第 900 次权重与固定速度对照第 200 次权重。两份权重各从 1 s 零指令后的姿态建立静止基线，再按 +0.50 m/s 做前进回放，在 4.00–4.60 s 期间取四种共同支撑状态。每个快照分成左右两条回放，施加 ±0.40 rad/s 持续 6 s，随后归零 1 s。所有回放走同一 MuJoCo 策略控制入口，控制周期为 20 ms。用 `mj_copyData` 复制快照中的积分和求解器状态，同时恢复上一动作与时间步。两份策略均为无循环状态 MLP。左右分支的首帧积分状态和上一动作逐项相同，Actor 观测仅偏航指令一项不同。 [MuJoCo 数据复制接口](https://mujoco.readthedocs.io/en/latest/APIreference/APIfunctions.html#mj-copydata) · [相位选取依据](https://github.com/Mtrya/go2-stride/issues/287#issuecomment-7439881235)

按切入后 0–0.5 s 和 3–6 s 分开统计实测偏航中位数。后半窗同时检查原有的三轴速度误差阈值，整段要求每足至少两次完整摆动。完整摆动和连续支撑滑速沿用上一节的原始轨迹口径。

20 条回放各完成 350 步，无跌倒，末段均停稳。两份权重各对右前／左后支撑相位重复一次右转，轨迹逐项相同。表中偏航单位为 rad/s，取切入后 3–6 s 的中位数。

| 切入时支撑足 | 900 左转 | 900 右转 | 固定 200 左转 | 固定 200 右转 |
| --- | ---: | ---: | ---: | ---: |
| 静止预段 | +0.313 | −0.010 | +0.267 | −0.024 |
| 右前、左后 | +0.068 | −0.008 | +0.254 | −0.017 |
| 左前、右前、左后 | +0.303 | −0.006 | +0.254 | **−0.224** |
| 仅右后 | +0.300 | −0.010 | +0.262 | −0.018 |
| 左后、右后 | +0.309 | **−0.307** | +0.272 | −0.008 |

八条前进切入的右转回放在首 0.5 s 均产生明显负偏航，实测中位数为 −0.309 至 −0.479 rad/s。后半窗仅两条右转达到速度误差阈值。第 900 次权重从左后、右后支撑切入时维持右转，左后足连续支撑 6 s，其余三足完整摆动 28／4／26 次。固定 200 从左前、右前、左后支撑切入后，在 2–3 s 降至 −0.024 rad/s，左前足于切入后 3.54 s 恢复触地，后半段右转重新加快。整段四足只有 19／1／1／0 次完整摆动。其余前进切入的右转均降至偏航绝对值低于 0.02 rad/s。两份权重的持续右转出现在不同快照，说明切入时的整个运动状态会影响持续响应。所有分支均未同时满足速度跟踪和四足换脚要求。 [脚本、逐帧轨迹和复算](https://github.com/Mtrya/go2-stride/releases/tag/yaw-entry-state-replay)

用 MuJoCo 4.1.0 在对应代码版本下复跑。两份权重分别来自原联合训练归档的 `joint-training/policy-0900.pt` 和纯转长支撑对照的 `existing/policy-0200.pt`。下列命令给两份权重使用可区分来源的文件名。

```bash
archive=/path/to/extracted-replay
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --locked python "$archive/replay_entry.py" \
  entry-output /path/to/joint-0900.pt /path/to/fixed-0200.pt
python /path/to/audit_entry.py entry-output
```

### 在 Genesis 复核前进切入纯转

[#289](https://github.com/Mtrya/go2-stride/issues/289) 在 Genesis 1.5.0 CPU 用上一节同两份权重复跑，沿用名义足端摩擦、20 ms 控制步、1 s 零指令和 +0.50 m/s 的前进前序。对每份权重分别取静止预段、4.00–4.60 s 内共同支撑模式的第一帧，以及 MuJoCo 已选的四个时刻。支撑配对按 Genesis 足连杆垂直力超过 1 N 判定，时间配对按前序时刻选取。各快照均以 ±0.40 rad/s 转向 6 s 后归零 1 s。用 `scene.get_state()` 和 `scene.reset(state=...)` 恢复同一个仿真快照，控制器另恢复上一动作、回合步数、足端计时和随机状态。 [Genesis 状态接口](https://genesis-world.readthedocs.io/en/latest/user_guide/configuration/checkpoints.html) · [MuJoCo 对照](https://github.com/Mtrya/go2-stride/releases/tag/yaw-entry-state-replay)

双向分支比较首帧关节位置、速度、上一动作和 Actor 观测。每份权重从一个前进快照重跑同向右转，复核速度、关节目标与足端位置的最大数值差和接触标签。报告切入后 0–0.5 s、1–2 s、2–3 s 和 3–6 s 的偏航实测中位数，后半窗记录三轴速度误差，并核对整段每足是否完成两次摆动。

两份权重的四种支撑模式均找到，另各取四个时间配对快照。36 条带标签的左右分支均完成 350 步，无跌倒，末段均停稳。两份权重各有一组支撑配对与时间配对指向同一快照。双向分支的首帧位置、速度和上一动作逐项相同，观测仅偏航指令一项变化。重复右转的逐帧速度、关节目标、足端位置和接触标签均完全相同。

| 静止或按支撑匹配的切入 | 900 切入时刻（s） | 900 右转（rad/s） | 固定 200 切入时刻（s） | 固定 200 右转（rad/s） |
| --- | ---: | ---: | ---: | ---: |
| 静止预段 | 1.00 | −0.008 | 1.00 | −0.020 |
| 右前、左后 | 4.08 | −0.008 | 4.18 | −0.019 |
| 左前、右前、左后 | 4.14 | −0.007 | 4.00 | −0.019 |
| 仅右后 | 4.02 | −0.009 | 4.08 | −0.014 |
| 左后、右后 | 4.04 | **−0.290** | 4.14 | −0.013 |

表中偏航取切入后 3–6 s 的中位数。第 900 次权重从 Genesis 的左后、右后支撑状态切入，在后半窗通过原有三轴速度误差阈值，四足完整摆动分别为 28／26／2／26 次。按 MuJoCo 的 4.22 s 时刻选取时，Genesis 四足当帧均未接触，仍达到 −0.290 rad/s，左后足只有一次完整摆动。该权重在两端都表现出前进切入的状态依赖，其中 Genesis 的支撑配对能满足转向速度与摆动判据，MuJoCo 的配对仍缺左后足摆动。固定 200 在 Genesis 所有切入的右转后半窗均低于 0.021 rad/s 的绝对幅值。现有结果支持从第 900 次权重检验按前序状态安排纯转的训练课程，并继续用静止和行进切入的评估防止只学会部分状态。 [Genesis 逐帧数据、脚本与复算](https://github.com/Mtrya/go2-stride/releases/tag/genesis-yaw-entry-state-replay)

从归档对应的仓库根目录运行，权重文件沿用 MuJoCo 复跑中的名称。

```bash
archive=/path/to/extracted-replay
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --locked --extra genesis \
  python "$archive/replay_genesis_entry.py" genesis-output \
  /path/to/joint-0900.pt /path/to/fixed-0200.pt
python /path/to/audit_genesis_entry.py genesis-output
```

## 取舍

这一配方在单种子、1,000 次更新内分别得到了较完整的平地走停能力和困难地形通过记录，十个检查点中仍缺同时满足两套判据的权重。保留第 800 次作为平地参照，第 900 次作为高台阶与高障碍参照。双速度续训复盘显示，固定 200 通过 8/10 条平地全路线，为这批联合 PPO 权重的最高值。固定 200 丢失两档 55 mm 清障与 45 mm 台阶。混合 200 保有 55 mm 高速清障，低速出界且高台阶跌倒。静止右转与逐足换脚仍有缺口。第 900 次权重在两端均可从少数前进状态恢复持续右转，静止切入仍接近停滞。下一轮训练优先检验切入前序。正式独立验收等待候选权重冻结。 [纯转向诊断](https://github.com/Mtrya/go2-stride/issues/280) [主策略工单](https://github.com/Mtrya/go2-stride/issues/275) · [独立验收](https://github.com/Mtrya/go2-stride/issues/27)

### 纯转向前序顺序对照

[#291](https://github.com/Mtrya/go2-stride/issues/291) 检验行走中切入纯转的训练暴露能否改善静止切入的转向，并保留走停和开发地形通行。两组从联合 PPO 第 900 次的同一权重初始化，用种子 1、1,024 个环境、24 步展开，在同一 Colab Tesla T4 上各续训 200 轮。预留 64 个平地环境，左右 ±0.40 rad/s 各占 32 个。两组 12 秒序列中的指令幅值及各段累计时长相同。停步切入组先以 0.50 m/s 前进 3 秒，再归零 1 秒。行走切入组先归零 1 秒，再以前进指令走 3 秒。之后两组均纯转 6 秒、归零 2 秒，其余环境沿用固定障碍速度组的课程、奖励和随机指令。 [训练代码](https://github.com/Mtrya/go2-stride/commit/5b32d37df4c137110583379b40e372c7b4f8004e) · [起始权重](https://github.com/Mtrya/go2-stride/releases/tag/joint-terrain-ppo-t4)

运行环境为 Python 3.13.16、Genesis 1.5.0、PyTorch 2.15.0 和 MuJoCo 4.1.0。两组各先冒烟 26 轮。每个方向 32 次切入均记录切入时的实测平移速度与触地组合。停步切入组左右平均速度分别为 0.049 和 0.042 m/s，行走切入组为 0.490 和 0.499 m/s。两组每个方向的试跑转向样本均为 9,600 步。

起始及两组第 100／200 轮权重使用同一套平地和开发地形回放命令。另对同一 MuJoCo 仿真快照发出左右相反的纯转指令，从 1 秒静止状态与 4.00–4.60 秒间命中预定触地组合的前进状态开始。平地转向的后半窗纵向、横向和偏航绝对误差中位数须不超过 0.10 m/s、0.10 m/s 和 0.20 rad/s，整段每足至少完成两次摆动。开发地形通行沿用机身终点与四足清障先于出侧界的口径。以原始足端和速度轨迹复算。

两组各完成 4,915,200 条转移，每个方向均有 256 次有效切入和 76,800 步纯转，预留环境没有提前终止。停后切入组的左右平均平移速度为 0.041／0.042 m/s，走动切入组为 0.516／0.512 m/s。走动切入让纯右转开始时的对角 FR／RL 支撑由 164／256 降到 102／256，全腾空由 0 增到 23 次。此前可持续右转的 RL／RR 支撑在两组纯右转中各出现 7 次。

| 权重 | 静止左／右转（rad/s） | 静止左／右完整摆动最少次数 | 平地路线 | 平地停步段 | 开发地形 | 45 mm 台阶 | 55 mm 障碍 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 起始 | +0.313／−0.010 | 0／0 | 5/10 | 22/22 | 5/10 | 通过 | 通过 |
| 停后 100 | +0.010／−0.019 | 0／0 | 4/10 | 22/22 | 3/10 | 跌倒 | 越界后清障 |
| 停后 200 | +0.316／−0.004 | 0／0 | 0/10 | 12/22 | 2/10 | 通过 | 越界后清障 |
| 走动 100 | +0.319／−0.019 | 0／0 | 5/10 | 22/22 | 3/10 | 未到终点 | 未到终点 |
| 走动 200 | +0.363／−0.030 | 0／0 | 5/10 | 22/22 | 3/10 | 跌倒 | 越界后清障 |

48 条配对回放全部跑满且无跌倒。起始权重从 RL／RR 支撑进入右转时，后半窗达到 −0.303 rad/s，左后足仍为零次完整摆动。四份续训权重的全部行走切入右转后半窗介于 −0.031 与 −0.013 rad/s。在可匹配的 RL／RR 支撑分支上，停后 200、走动 100 和走动 200 分别为 −0.015、−0.021 和 −0.022 rad/s。停后 100 的前序采样窗口未命中该触地组合。四份同期权重从静止右转时四足均无完整摆动。从静止左转时，走动 200 的偏航最接近指令，右前和左后仍整段无完整摆动。

这一种子和预算下，走动切入扩展了训练前序的实际速度和触地分布，未恢复行走或静止切入的右转，且四份续训权重都失去 55 mm 障碍的侧界内通行。保留起始权重作难地形参照。下一轮从零测试新的转向奖励配比与障碍速度课程。 [配置、权重、训练日志、逐帧轨迹与复算](https://github.com/Mtrya/go2-stride/releases/tag/turn-entry-curriculum-t4)

将归档解包。从所列训练提交的仓库根目录运行。重跑配对回放时，可再传入归档中的任一续训检查点。完整的两臂运行与评估顺序在归档的 `compare.sh` 中。

```bash
archive=/path/to/extracted-comparison
initial=/path/to/joint-training/policy-0900.pt
run=$(mktemp -d)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl
for arm in stop-last forward-last; do
  uv run --locked --extra genesis go2-genesis-train --device cuda \
    --config "$archive/$arm.toml" --init-policy "$initial" \
    --iterations 200 --output "$run/$arm"
done
PYTHONPATH="$PWD/tools" uv run --locked python "$archive/screen.py" "$run/screen" \
  "$initial" "$run/stop-last/policy-0100.pt" "$run/stop-last/policy-0200.pt" \
  "$run/forward-last/policy-0100.pt" "$run/forward-last/policy-0200.pt"
uv run --locked python "$archive/replay_entry.py" "$run/entry-reference" "$initial"
python /path/to/audit_turn_entry.py "$PWD" "$archive"
```

## 从随机初始化联合训练偏航与开发粗地形

[#294](https://github.com/Mtrya/go2-stride/issues/294) 从随机初始化训练单一本体 Actor，检验更高的偏航跟踪权重、纯转时逐足长支撑惩罚和多档障碍巡航是否能兼顾走停、双向转弯与困难地形。前序切入对照的两组续训均未恢复静止右转，并失去原权重在 55 mm 障碍上的侧界内清障。这一轮使用整套配方进行候选筛查，各项改动的独立贡献留给后续对照。

训练保留原生 45 维本体输入、三层 MLP（512／256／128）和观测归一化，Critic 继续使用机身线速度与地形探针。线速度跟踪权重为 2.0，偏航从 0.4 提至 1.0，偏航误差尺度维持 0.25。纯转指令绝对值达到 0.30 rad/s 时对过长足端支撑加权 0.3。障碍环境分配 0.30／0.34／0.42／0.50／0.55 m/s 五档巡航，坡面和台阶各保持 0.50 m/s。粗地形继续使用 1 秒中途停顿及原三级难度。Colab Tesla T4 用种子 1、1,024 个环境和 24 步展开训练，每 100 次更新保存权重。 [训练代码与配置](https://github.com/Mtrya/go2-stride/commit/6dc3ccfcd5958b48d32bf5eca1c9ed2f9d5318c0) · [Unitree Go2 奖励配置](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/go2/velocity_env_cfg.py)

沿用固定 10 条平地路线与 10 条开发地形。平地运动段按三轴误差与每足至少两次完整摆动判定，停步段要求后半窗平移速度中位数不超过 0.08 m/s、绝对偏航不超过 0.10 rad/s。开发地形路线要求无跌倒，并在首次出侧界前完成路线及适用的四足清障。筛查检查点为 100／200／300／500／700／1,000 次更新。预留场景归 #27 独立验收。

3 次 GPU 更新的冒烟确认了左右纯转采样、五档障碍巡航采样、权重保存与 MuJoCo 常规入口；同一冒烟权重在 MuJoCo 跑完 500 步且数值有限。第 200 次额外固定名义摩擦、20 ms 控制步和初始 Actor 观测，在 Genesis 与 MuJoCo 确定性回放 1 秒零指令、6 秒纯转与 1 秒归零。两端的左右纯转回放均跑满 400 步，初始观测逐项相同。

正式训练完成 1,000 次 PPO 更新与 24,576,000 条转移。运行环境为 Python 3.13.16、Genesis 1.5.0、PyTorch 2.15.0 和 MuJoCo 4.1.0。补筛 400／600／800／900 次的平地路线后，前两份未通过双向偏航，后两份通过右转，于是补测后两份的开发地形。

| 权重 | 平地路线 | 平地运动段 | 平地停步 | 静止左／右转（rad/s） | 左／右最少逐足完整摆动 | 开发地形 | 45 mm 台阶 | 55 mm 障碍 |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- | --- |
| 100 | 0/10 | 0/12 | 18/22 | +0.002／−0.005 | 0／0 | 6/10 | 未到终点 | 未到终点 |
| 200 | 0/10 | 4/12 | 5/22 | +0.001／−0.017 | 0／0 | 8/10 | 通过 | 未到终点 |
| 300 | 0/10 | 4/12 | 0/22 | +0.503／−0.115 | 0／0 | 6/10 | 清障后跌倒 | 未到终点 |
| 400 | 4/10 | 6/12 | 21/22 | +0.404／−0.373 | 0／0 | 未测 | 未测 | 未测 |
| 500 | 4/10 | 6/12 | 21/22 | +0.008／−0.371 | 0／0 | 9/10 | 通过 | 未到终点 |
| 600 | 4/10 | 5/12 | 22/22 | +0.009／−0.367 | 0／0 | 未测 | 未测 | 未测 |
| 700 | 5/10 | 7/12 | 22/22 | +0.027／−0.281 | 0／0 | 9/10 | 通过 | 越界后清障 |
| 800 | 5/10 | 6/12 | 22/22 | +0.019／−0.448 | 0／3 | 9/10 | 通过 | 未到终点 |
| 900 | 5/10 | 6/12 | 22/22 | +0.016／−0.355 | 0／2 | 10/10 | 通过 | 通过 |
| 1,000 | 4/10 | 5/12 | 22/22 | +0.021／−0.331 | 0／1 | 10/10 | 通过 | 通过 |

第 200 次权重的 Genesis 静止左／右转后半窗为 +0.001／−0.028 rad/s，MuJoCo 为 +0.001／−0.017 rad/s。两端都复现了静止接令后近乎停转。训练第 501–700 次期间，采样动作下纯左／右转的实测平均偏航为 +0.355／−0.453 rad/s，右后足在纯右转中连续支撑超过 0.35 s 的步数占 22.4%，比第 301–500 次的 5.0% 增加。固定回放和训练统计覆盖的起始状态与动作采样方式不同。

第 800／900 次静止右转的逐足完整摆动分别为 3／5／10／3 与 3／7／13／2 次，足序为左前、右前、左后、右后。第 900 次右后足最长连续支撑 2.44 s，两次离地分别持续 0.04 与 0.06 s。它达到本轮的跟踪和摆动次数门槛，仍有长支撑。第 1,000 次右后足降为一次完整摆动。十份中没有一份达到纯左转判据。

第 700 次在 55 mm 障碍上于 8.26 s 出侧界，8.32 s 四足清障。第 900 次的四足清障、机身越过终点和首次出界分别在 8.34、8.36 和 8.58 s，末段停稳。第 1,000 次分别在 8.18 和 8.34 s 清障及到达终点，全程留在侧界内。两份权重均通过 10 条开发地形和 10 段地形末段停步。第 900 次还通过静止右转，因此保留它作为后续候选训练起点。它还缺左右单轴横移、静止左转、后退组合及平地换向五条完整路线。独立预留验收继续等待同一权重满足开发门槛。 [权重、配置、复算与原始轨迹](https://github.com/Mtrya/go2-stride/releases/tag/joint-ppo-yaw-tracking-t4)

从上文训练源码的仓库根目录运行。将发布的主归档解包到 `archive`，两个审计脚本放在同一目录。

```bash
archive=/path/to/extracted-training
run=$(mktemp -d)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
uv run --locked --extra genesis go2-genesis-train --device cuda \
  --config configs/rough-terrain-joint-ppo-yaw-tracking.toml --output "$run/training"
PYTHONPATH="$PWD/tools" uv run --locked python "$archive/provenance/screen.py" \
  "$run/development" "$run/training/policy-0900.pt" "$run/training/policy-1000.pt"
uv run --locked --extra genesis python "$archive/paired-tools/paired_turns.py" \
  "$run/paired-200" "$run/training/policy-0200.pt"
python /path/to/audit_fresh_screen.py "$PWD" "$archive" 1000
```

## 用固定镜像参考训练纯左转

[#296](https://github.com/Mtrya/go2-stride/issues/296) 问的是，已能右转的第 900 轮策略能否借助反射后的训练目标学到静止左转，并保留原右转、停步和困难地形通行。两组均从同一 [第 900 轮权重](https://github.com/Mtrya/go2-stride/releases/tag/joint-ppo-yaw-tracking-t4) 初始化。前置回放固定原策略最初 1 秒的站停过程，原权重的纯左转后半段为 +0.016 rad/s，四足均无完整摆动。转向段用右转策略的左右反射动作可达到 +0.333 rad/s，左前、右前、左后、右后各有 11／2／4／13 次完整摆动。该轨迹用于确认固定目标在匹配的转向起点上可行。

两组在同一 Colab T4 上使用种子 1、1,024 并行环境和 24 步采样，奖励、地形与指令课程沿用从零联合训练。每组 100 次更新，在第 50 和 100 次保存权重。监督组仅选平地纵向和横向指令均为零且偏航指令为 +0.30 rad/s 或更高的样本。将这些帧的指令、本体观测与前一步动作作矢状面反射，输入冻结的起始 Actor，再将其有界关节动作反射回目标方向。Actor 的有界均值动作与该目标的均方误差以 0.5 权重加入 PPO 损失。对照组权重为 0。镜像用于训练目标，部署沿用单一普通 Actor。 [实现及执行版本](https://github.com/Mtrya/go2-stride/commit/164b733eee2fd8195243ca9abac5143ae40253af) · [镜像损失原文](https://arxiv.org/html/2403.04359#S3.SS1)

两组的 3 次更新冒烟中，首轮指令计数、摔倒数、转移数及平均奖励一致。监督组三个 rollout 分别有 624 个符合条件的转移。两份冒烟权重均从普通 MuJoCo 入口完成 500 步并保持数值有限。固定回放沿用 10 条平地路线、22 段平地停步和 10 条开发地形。纯转仍要求后半段满足速度误差门槛且每足至少两次完整摆动。

两组各完成 2,457,600 条转移。监督组实际左转样本的有界动作均方误差由第 1 次更新的 0.226 降至第 100 次的 0.033。第 100 次更新时，训练累计纯左／右转平均偏航为对照 +0.384／−0.444 rad/s、监督 +0.353／−0.440 rad/s。训练中的观测来自采样动作和多种接令状态，固定回放由静止起步并使用均值动作。

| 权重 | 平地路线 | 平地停步 | 静止左／右转后半段（rad/s） | 左／右最少逐足完整摆动 | 开发地形 | 55 mm 障碍 |
| --- | ---: | ---: | --- | --- | ---: | --- |
| 起始 900 | 5/10 | 22/22 | +0.016／−0.355 | 0／2 | 10/10 | 通过 |
| 对照 50 | 5/10 | 22/22 | +0.372／−0.357 | 0／0 | 8/10 | 出界后清障 |
| 对照 100 | 4/10 | 22/22 | +0.013／−0.362 | 0／0 | 10/10 | 通过 |
| 监督 50 | 4/10 | 22/22 | +0.015／−0.342 | 0／1 | 9/10 | 出界后清障 |
| 监督 100 | 4/10 | 21/22 | +0.440／−0.279 | 0／1 | 9/10 | 出界后清障 |

对照 50 和监督 100 的静止左转都恢复了可持续偏航，但两份权重各有两足缺摆。前者左前和右后缺摆，后者右前和右后缺摆。监督 100 左前／右前／左后／右后的完整摆动为 45／0／2／0 次，原参考则是 11／2／4／13 次。两组续训后均未保住起点的完整右转。四份权重均通过 45 mm 台阶与 10/10 段开发地形末段停步。55 mm 障碍上，监督 50 在 8.36 s 机身过线，8.38 s 首次越侧界，8.46 s 四足清障。

在成功的镜像左转参考轨迹上逐帧固定观测、动作目标和物理回放，比较同一批输入下的有界动作。监督 100 把接令后 0.5 s 的关节动作 RMS 差从起点的 0.646 降到 0.245，后半段仍为 0.695，接近起点的 0.716。对照 100 的对应数值为 0.664 和 0.733。对同一第 900 轮的原右转轨迹与 55 mm 障碍巡航轨迹，监督 100 的动作 RMS 差分别为 0.134 和 0.133，对照 100 为 0.089 和 0.119。这些同状态推理结果定位了进入与持续阶段的拟合差距，与闭环回放中的换脚结果一起判读。

这组配方学到了部分左转接令动作，尚未在固定回放中实现完整左转，也没有保住已有右转。保留第 900 轮作候选训练起点。后续对照应让监督样本覆盖成功参考的持续阶段，并度量对原有右转和清障动作的保持。 [配置、权重、原始轨迹与复算](https://github.com/Mtrya/go2-stride/releases/tag/left-yaw-supervision-t4)

用发布所列训练提交复跑。把对照归档解包到 `archive`，从起始权重发布中取出 `policy-0900.pt`。评估脚本和两个审计脚本同样可从发布下载。

```bash
archive=/path/to/extracted-comparison
initial=/path/to/policy-0900.pt
run=$(mktemp -d)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl
for arm in control left-supervision; do
  uv run --locked --extra genesis go2-genesis-train --device cuda \
    --config "$archive/$arm.toml" --init-policy "$initial" --output "$run/$arm"
done
PYTHONPATH="$PWD/tools" uv run --locked python /path/to/screen.py "$run/screens" \
  "$initial" "$run/control/policy-0050.pt" "$run/control/policy-0100.pt" \
  "$run/left-supervision/policy-0050.pt" "$run/left-supervision/policy-0100.pt"
python /path/to/audit_left_yaw.py "$PWD" "$archive"
```

## 比较左转接令与持续阶段的参考状态

[#299](https://github.com/Mtrya/go2-stride/issues/299) 比较两种固定参考覆盖范围。两组在 Colab T4 从同一第 900 次权重初始化，复用 #296 的成功参考轨迹，继续执行 Genesis PPO 采样。每个小批为左转接令、第二组左转、右转和 55 mm 障碍分别抽取 64 帧，每组有界均值动作均方误差的权重为 0.25。仅接令组的两组左转样本都来自接令后 0.5 s 的 25 帧，覆盖持续阶段的组将其中一组替换为随后 5.5 s 的 275 帧。右转、清障参考和各组抽样的随机种子一致。只有训练读取参考状态，普通 MuJoCo 入口直接执行同一个本体 Actor。 [训练代码](https://github.com/Mtrya/go2-stride/commit/96bc44518cbb76b2363feb9a2c78aad9f7cbbc2c) · [参考轨迹](https://github.com/Mtrya/go2-stride/releases/tag/left-yaw-supervision-t4)

两组的首轮 Genesis 采样计数、奖励和摔倒记录一致。3 次更新后的两份权重分别完成 500 步数值有限的 MuJoCo 冒烟回放。正式训练沿用 1,024 个环境和 24 步展开，各完成 100 次更新和 2,457,600 条转移。复算使用同一套十条平地路线与十条开发地形，由原始速度和逐足轨迹重新计算各段通过情况。纯转仍要求速度误差达标且四足各完成至少两次摆动。

| 权重 | 平地路线 | 平地停步 | 静止左／右转后半段（rad/s） | 左／右最少逐足完整摆动 | 开发地形 | 55 mm 四足清障 |
| --- | ---: | ---: | --- | --- | ---: | --- |
| 起始 900 | 5/10 | 22/22 | +0.016／−0.355 | 0／2 | 10/10 | 8.34 s，出界前 |
| 仅接令 50 | 5/10 | 22/22 | +0.013／−0.358 | 0／1 | 10/10 | 8.06 s，未出界 |
| 仅接令 100 | 6/10 | 22/22 | +0.438／−0.373 | 2／3 | 10/10 | 7.64 s，未出界 |
| 覆盖持续阶段 50 | 5/10 | 22/22 | +0.409／−0.360 | 0／1 | 7/10 | 8.42 s，出界后 |
| 覆盖持续阶段 100 | 6/10 | 22/22 | +0.416／−0.336 | 0／2 | 10/10 | 8.70 s，出界前 |

覆盖持续阶段的第 100 次权重在固定左转参考的后半段达到 0.112 的动作 RMS 差，仅接令组为 0.720，起点为 0.716。覆盖持续阶段组在实际左转回放中仍有两足从未完成一次摆动。仅接令组第 100 次的实跑换脚次数为 2／28／31／2，右转为 3／9／14／3。它同时保住 45 mm 台阶、55 mm 障碍和 10/10 段开发地形停步，可用作下一轮训练起点。左右转向的逐足摆动次数仍不均衡，结论限于固定回放与本轮单一训练种子。

这份权重剩余四条平地路线为左移、右移、后退组合和换向。失败段的三个速度分量均满足跟踪判据，且都无摔倒。左移和后退组合的左前足各零次完整摆动，右移右后足一次。换向中的两个横移段分别复现相同缺足。左移和后退组合的左前足在各自 6 s 内持续接地，支撑滑速中位数分别为 0.046 和 0.190 m/s。右移的右后足接地占 90.7%，最大连续支撑 0.52 s。下一步优先核对有四足摆动的同指令参考和进入状态，保留本轮已通过的停步、两向转向和复杂地形。 [参考复核 #300](https://github.com/Mtrya/go2-stride/issues/300)预留地形和实体手柄验收继续由 [#27](https://github.com/Mtrya/go2-stride/issues/27) 负责。 [权重、原始轨迹、复算脚本和录像](https://github.com/Mtrya/go2-stride/releases/tag/left-turn-reference-windows-t4)

复跑时将本节的训练归档解包到 `archive`，将 #296 的参考动作归档解包并把 `references` 指向包含三份 NPZ 的目录。从第 900 次权重发布取 `policy-0900.pt`，按本节训练提交检出仓库。

```bash
archive=/path/to/extracted-comparison
references=/path/to/reference-action-audit
initial=/path/to/policy-0900.pt
run=$(mktemp -d)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl
for arm in entry sustained; do
  uv run --locked --extra genesis go2-genesis-train --device cuda \
    --config "$archive/recipe.toml" --init-policy "$initial" \
    --left-yaw-reference-dir "$references" --left-yaw-reference-window "$arm" \
    --output "$run/$arm"
done
PYTHONPATH="$PWD/tools" uv run --locked python "$archive/screen.py" "$run/screens" \
  "$initial" "$run/entry/policy-0050.pt" "$run/entry/policy-0100.pt" \
  "$run/sustained/policy-0050.pt" "$run/sustained/policy-0100.pt"
python /path/to/audit_left_yaw_windows.py "$PWD" "$archive"
```
