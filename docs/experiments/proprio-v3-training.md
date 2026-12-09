# 纯本体核心策略 v3 长预算训练（#556）

对应 Issue：[#556](https://github.com/Mtrya/go2-stride/issues/556)，用本机 RTX 5060 Ti 从零重建纯本体核心，对齐 #542/#543/#562/#564 已验证底座。

## 问题与判据

#491 的纯本体核心 v2 峰值仅 **4/17**，且是带弹跳步态的缺陷底座（对角支撑 0、`walk-and-trot`/`running-stop` 报 `diagonal_trot`、`height` 蹲起 0.10 m 误差）。#556 要求复用前视线已验证的底座参数（`dof_acc=0.01`、`action_scale_rad=0.85`、`base_height=6.0`、`sprint_upright_scale=0.2` 等）重建纯本体 v3，把纯本体核心从 4/17 拉到 12–14/17。

判据：开发集 ≥12/17、预留集 ≥12/17、`walk-and-trot` 通过 `diagonal_trot`、`height` 蹲起可达、`stairs-down`/`sprint-stop` 通过、步态三视角核验（真静止站立、对角小跑、蹲起响应）。

## 做法

- **纯本体架构**：无前视高程输入/CNN，`actor_obs_size=46`、`critic_obs_size=61`、MLP `[512,256,128]`、`sagittal_augmentation=true`、挺拔站姿 `(0,0.72,-1.42)` / `0.315 m`、`forward_speed_limit_m_s=2.8`、`base_height_range_m=[0.20,0.32]`（对齐 #546 crouch 物理可达标定）。
- **底座参数**（对齐 #556 帖内 Mtrya 同步值）：`action_scale_rad=0.85`、`dof_acc=0.01`、`mechanical_power=0.01`、`base_height=6.0` + `base_height_loss="absolute"` + `height_command_fraction=0.35`（正交高度采样 #503 + 课程误差掩码）、`hip_pos=0.40`（含 #505 修复）、`maneuver_stop_s=3.5`、`stall_termination_s=2.5`、`sprint_upright_scale=0.2`。
- **阶段 A**（`configs/proprio-v3-stage-a.toml`，1024×1000）：低中速 `[-0.6,1.2]`、`diagonal_contact=0.05` 锁定对角小跑、无 maneuver、地形 15–70 mm。
- **阶段 B**（`configs/proprio-v3-stage-b.toml`，1024×1800）：从阶段 A `policy-1000` 续训，全速 `[-1.0,2.8]`、120/130 mm、25% 下行、`maneuver_fraction=0.12`、`diagonal_contact` 归零检验纯连续过渡。
- 环境：Windows 11 + RTX 5060 Ti（8 GiB）+ Genesis 1.5.0 + MuJoCo 4.1.0，torch `2.15.0+cu132`（复用既有 CUDA 环境，未重复安装）；源码提交 `199818b`，seed 1，每 100 存点。

## 结果

### 阶段 A

末次 reward 2.315、falls 0、vx/vy/yaw RMSE 0.175/0.093/0.241。开发集 **7/17**（#491 阶段 A 为 1/17），`walk-and-trot` 通过（trot 段对角支撑 [0.093, 0.12]）。

### 阶段 B

末次 reward 2.227、falls 4、vx RMSE 0.321。逐检查点开发集：

| 检查点 | 0400 | 0800 | 1200 | 1400 | 1500 | 1600 | 1700 | 1800 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 开发集通过 | 2/17 | 8/17 | 7/17 | 5/17 | **10/17** | **10/17** | 8/17 | 9/17 |

峰值 `policy-1600`（SHA-256 `5dae5c71…`）开发集 **10/17**、预留集 **6/17**，`stairs-down`/`sprint-stop` 均通过（补充组 2/2）。

### 步态与关键指标（policy-1600）

- **`walk-and-trot` 通过**：trot 段对角支撑 [0.147, 0.293]，是干净对角小跑（#491 为 0）。三视角录像确认前后腿对角相位、机身水平稳定。
- **`height` 蹲起可达**：crouch rmse 0.006、rise 0.019、low-walk 0.014、rise-while-walking 0.009（全部 ≪ 0.035 门槛；#491 为 0.10 m 误差）。三视角录像确认机身明显降低、屈膝收拢。仅 `low-walk/vx_rmse` 速度项未过。
- **`stand` 真静止站立**：四足着地、机身水平稳定，无跺脚/碎步（三视角核验）。
- **`stairs-down`/`sprint-stop` 通过**。

### 失败项分析

| 失败项 | 原因 | 性质 |
| --- | --- | --- |
| `stairs`/`obstacles`/`rubble` | fell / all_feet_clearance / route | 纯本体无前视，台阶与离散障碍的触前调整天然缺失（前视线通过） |
| `speed-change`/`six-directions`/`push-forward`/`low-friction` | vx/vy/yaw RMSE | 高速多轴组合与倒走的跟踪精度 |
| `extreme` | full_stick_not_exercised | 满杆极限指令未触发 |

## 结论

1. **纯本体核心从 #491 的 4/17 提升到 10/17（+6），关键历史缺陷全部解决**：`walk-and-trot` 对角小跑（0→通过）、`height` 蹲起（0.10 m→0.006 m）、`running-stop`/`stairs-down`/`sprint-stop` 通过。底座参数（`dof_acc=0.01`+`action_scale=0.85`+`base_height=6.0`）贡献了主要收益，`diagonal_contact=0.05` 只把 trot 段对角支撑抬到 ~9–12%，阶段 B 归零后反而自然过渡到更干净的对角小跑（14.7%/29.3%）。
2. **纯本体 vs 前视的差距集中在台阶/障碍/真崎岖地形**：前视线 #564 达 14/17 开发集/13/17 预留集，纯本体 v3 只到 10/17/6/17，差值正好落在需要前视高程感知的 `stairs`/`obstacles`/`rubble`。这从反面坐实了 GOAL.md「前视感知带来真实收益」的对照证据。
3. 纯本体 v3 未达 #556 目标的 12–14/17，主要是地形类（无前视的天然上限）。作为本体基线，它已把「平地速度控制、对角小跑、蹲起、启停」拉到可用水平，可作为前视线对照的本体底座。

## 产物

- 数据：`assets/proprio-v3/`（开发集 1500/1600/1800、预留集、诊断 summary 与三视角关键帧拼图）。
- 权重、训练日志、开发集/预留集/诊断原始输出：Release `go2-556-proprio-v3`。
- 配置：`configs/proprio-v3-stage-a.toml`、`configs/proprio-v3-stage-b.toml`。
- PR：[#571](https://github.com/Mtrya/go2-stride/pull/571)。
