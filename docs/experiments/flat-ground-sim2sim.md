# Genesis 平地训练与 MuJoCo 迁移

## 问题与判据

[Issue #4](https://github.com/Mtrya/go2-stride/issues/4) 验证同一份 Go2 策略权重能否从 Genesis 训练直接迁移到 MuJoCo，在默认 10 秒序列中跟踪前后、横向及转向速度。比较零动作站立对照与训练策略的逐轴 RMSE、首跌时间和指令稳定后半段的实测速度中位数。用跟随录像观察直行时的对角节律，以及变速和转向时的拖脚、滑移和机身抖动。

## 运行配置

用两边共用的 Menagerie `unitree_go2/go2.xml`，控制周期 20 ms，物理步长 2 ms。训练载入同一份 MJCF 碰撞几何，按关节名设置共享 PD 增益和 MuJoCo 编译出的力矩限制。Genesis 使用 MuJoCo 兼容模式及椭圆摩擦锥，训练时在各环境对四个小腿链接的摩擦系数同时乘以 0.75 到 1.25 的随机因子。记录文件 `config.json` 包含两边读回的模型参数、控制配置和实际软件版本。公开例程中的速度跟踪奖励和 Rudin 等人的足端腾空奖励提供了初版配置的参考。 [Genesis Go2 示例](https://genesis-world.readthedocs.io/en/v1.4.5/user_guide/policy_training/examples/locomotion.html) · [Rudin 等](https://proceedings.mlr.press/v164/rudin22a.html)

| 核对项 | 两边的结果 |
| --- | --- |
| 总质量 | 15.206408 kg |
| 关节阻尼、库仑摩擦、反射惯量 | 2 N·m·s/rad、0.2 N·m、0.01 kg·m²，对每个驱动关节相同 |
| PD 与力矩限制 | 40 N·m/rad、1 N·m·s/rad。髋外展和大腿为 ±23.7 N·m，小腿为 ±45.43 N·m |
| 站立关节角 | 每条腿 0、0.9、−1.8 rad，按 FL、FR、RL、RR 映射 |
| 足端碰撞球 | 四只脚各一个半径 0.022 m 的球，相对小腿链接偏移 (−0.002, 0, −0.213) m |

CPU 冒烟运行使用 Genesis World 1.5.0、PyTorch 2.15.0+cpu、MuJoCo 4.1.0 和种子 1。训练 2 个环境，每个采 8 步，执行一次 PPO 更新。以下命令从源码复跑同一流程。

```bash
uv sync --locked --extra genesis
uv run --locked --extra genesis go2-genesis-train --device cpu --num-envs 2 --rollout-steps 8 --iterations 1 --seed 1 --output /tmp/go2-flat-smoke
MUJOCO_GL=egl uv run --locked go2-mujoco-eval /tmp/go2-flat-smoke/policy-0001.pt --metrics-out /tmp/go2-flat-smoke/mujoco.json --trajectory-out /tmp/go2-flat-smoke/mujoco.csv --video-out /tmp/go2-flat-smoke/mujoco.mp4
```

## 结果与当前判断

| 权重 | 存活时间 | 前向 RMSE (m/s) | 横向 RMSE (m/s) | 转向 RMSE (rad/s) | 平面路程 (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 零动作站立 | 10.0 s | 0.596 | 0.158 | 0.253 | 0.043 |
| CPU 冒烟权重 | 10.0 s | 0.596 | 0.158 | 0.253 | 0.036 |
| T4 初版，第 300 次更新 | 10.0 s | 0.582 | 0.156 | 0.264 | 0.255 |
| 沿指令方向奖励，第 200 次更新 | 10.0 s | 0.571 | 0.163 | 0.297 | 0.381 |
| 动作幅度 0.50 rad，第 200 次更新 | 10.0 s | 0.604 | 0.125 | 0.201 | 0.470 |

CPU 冒烟跑通了采样、更新、权重保存和 MuJoCo 加载。T4 初版在 Genesis 和 MuJoCo 中均能维持站姿。以第 100 次更新的同一份权重跑两边的默认序列，前向 RMSE 分别为 0.601 和 0.600 m/s。Genesis 的 0.6 和 1.0 m/s 指令段后半段前向速度中位数分别为 −0.003 和 −0.002 m/s。第 300 次更新的 MuJoCo 跟随录像显示四足持续着地，指令切换引起关节姿态变化和小幅位移。四段运动指令中，四足均未出现离地后重新触地。此结果把早期瓶颈定位到学步阶段。

### T4 首轮训练

在 Colab Tesla T4 上从 [6939445](https://github.com/Mtrya/go2-stride/commit/6939445607c4877a0c58aca48dcde18eb2cdbc19) 运行初版。使用种子 1、1024 个并行环境、每轮 24 步。检查点持续接近站立对照后，保留第 300 次更新的权重，共 7,372,800 条转移。将剩余更新用于直接奖励沿指令方向的速度分量。这个奖励按各轴速度范围归一化，并在达到指令幅值后封顶，因此即使初始速度接近零也能区分沿指令和逆指令的运动。

```bash
uv run --locked --extra genesis go2-genesis-train --device cuda --seed 1 --num-envs 1024 --rollout-steps 24 --iterations 300 --output /tmp/go2-flat-baseline
uv run --locked --extra genesis go2-genesis-train --device cuda --seed 1 --num-envs 1024 --rollout-steps 24 --iterations 200 --config configs/flat-ground-progress.toml --output /tmp/go2-flat-progress
```

沿指令方向奖励对照减少了少量前向误差，横向和转向误差上升。四段运动指令中仍观察不到足端离地后重新触地。用同一个 0.54 s 周期、对角相位相差半周期的开环关节目标在 MuJoCo 核对动作范围。目标摆动最高点相对支撑期抬高 0.065 m。在 0.25 rad 幅度限制下，启动后的四个足端碰撞球最低点均未离地。在 0.50 rad 限制下，两只前足最高离开地面约 8 mm，两只后足仍贴地。这个受控现象支持进一步比较动作幅度。

对照使用 [242ea3d](https://github.com/Mtrya/go2-stride/commit/242ea3d4555fcfe7fc5f0838ae7a0abb521bed50)。进一步用 [f7a1c4d](https://github.com/Mtrya/go2-stride/commit/f7a1c4d) 保留方向奖励、种子、环境数和更新数，只将动作幅度改为 0.50 rad。

```bash
uv run --locked --extra genesis go2-genesis-train --device cuda --seed 1 --num-envs 1024 --rollout-steps 24 --iterations 200 --config configs/flat-ground-wider-actions.toml --output /tmp/go2-flat-wider
```

0.50 rad 策略在 `(0.4, −0.25, −0.4)` 的右转组合指令段后半段，实测三轴中位数为 `(−0.068, −0.164, −0.587)`。车身向指定的横向和转向方向移动，前向速度为负。该段录像可见前足反复抬落、后足贴地移动，两只后足接触期间的足端球心平面速度中位数约为 0.10 和 0.23 m/s。0.6 和 1.0 m/s 直行段后半段的前向速度中位数仍接近零。三组试验都能完成 10 秒序列，但当前权重尚未建立可靠的直行步态，实测数据还不足以给三轴确定通过范围。下轮用较低速度的单轴直行检查策略是否能建立连续对角步态，再复核三轴组合。

权重、实际运行配置、训练日志、MuJoCo 速度轨迹和两段跟随录像已发布到团队仓库。 [平地试验产物](https://github.com/Mtrya/go2-stride/releases/tag/flat-ground-pilot)

### 固定前向指令与对角步态

沿用 0.50 rad 对照的奖励、动作范围、种子和采样规模，将训练指令改成持续前向 0.5 m/s，检查收窄指令分布能否先学出直行。速度取自 Genesis 的 Go2 教程配置。完成 200 次更新，分别重放第 100 和 200 次检查点。验证序列为 1 s 零指令、6 s 前向 0.5 m/s、1 s 零指令。 [Genesis Go2 教程配置](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/examples/locomotion/go2_train.py) · [训练实现](https://github.com/Mtrya/go2-stride/commit/b10a1a5198405558c729df1ab454c103eea5c729)

```bash
uv run --locked --extra genesis go2-genesis-train --device cuda --seed 1 --num-envs 1024 --rollout-steps 24 --iterations 200 --config configs/flat-ground-forward.toml --output /tmp/go2-forward
```

| 检查点 | 2–7 s 前向速度中位数 | 7.5–8 s 前向速度中位数 | 2–7 s 仅一对对角足接触的占比 | 摔倒 |
| --- | ---: | ---: | ---: | --- |
| 100 | 0.569 m/s | 0.517 m/s | 75.7% | 否 |
| 200 | 0.522 m/s | 0.484 m/s | 75.7% | 否 |

第 200 次检查点在 251 个稳定段采样点上有 95 个由左前与右后足支撑，另有 95 个由右前与左后足支撑。速度在目标附近，两对支撑交替出现。停步段仍维持前进，所以选取直行误差较低的第 200 次检查点作为初始化，将停步、单轴以及三轴组合加入训练分布。此阶段重新创建 PPO 优化器，沿用策略权重和控制参数。

```bash
uv run --locked --extra genesis go2-genesis-train --device cuda --seed 1 --num-envs 1024 --rollout-steps 24 --iterations 200 --config configs/flat-ground-mixed.toml --init-policy /tmp/go2-forward/policy-0200.pt --output /tmp/go2-mixed
```

### 混合指令继续训练

混合训练的指令范围为前向 −0.35 到 0.75 m/s、横向 ±0.25 m/s 和转向 ±0.65 rad/s。分别使用停步、0.45 m/s、0.65 m/s、左转组合 `(0.4, 0.2, 0.45)`、反向组合 `(−0.25, −0.15, −0.4)`、停步做固定回放。

| MuJoCo 权重 | 前向 RMSE (m/s) | 横向 RMSE (m/s) | 转向 RMSE (rad/s) | 摔倒 |
| --- | ---: | ---: | ---: | --- |
| 混合训练第 100 次更新 | 0.290 | 0.119 | 0.208 | 否 |
| 混合训练第 200 次更新 | 0.390 | 0.078 | 0.147 | 否 |

第 200 次检查点在左转组合段后半段的实测中位数为 `(0.286, 0.079, 0.405)`，两个纯前向段都只有约 0.002 m/s。将同一权重和序列在 Genesis 回放，两个纯前向段仍约为 0.002 m/s，左转组合对应 `(0.286, 0.106, 0.469)`。这次组合训练改善了部分转向跟踪，原有直行步态在该序列中消失，两边的重复结果支持继续调整训练的指令分布。用相同初始权重做一组对照，三分之一的重采样保留前向 0.5 m/s，其余沿用混合分布。

```bash
uv run --locked --extra genesis go2-genesis-train --device cuda --seed 1 --num-envs 1024 --rollout-steps 24 --iterations 200 --config configs/flat-ground-mixed-with-anchor.toml --init-policy /tmp/go2-forward/policy-0200.pt --output /tmp/go2-anchor
```

### 保留前进样本后的平地基线

三组训练均使用 Colab T4、种子 1 和 4,915,200 条转移。保留前进样本的训练使用 [04780e7](https://github.com/Mtrya/go2-stride/commit/04780e7886821da112781e7893e062c14e6a17e4)。同一 12.5 s 序列中，第 100 次检查点的逐轴 RMSE 为 0.160 m/s、0.110 m/s、0.175 rad/s，第 200 次为 0.149 m/s、0.090 m/s、0.126 rad/s。两次回放均走完整个序列。选第 200 次检查点作为首版平地基线。

| 指令 | 第 100 次实测中位数 | 第 200 次实测中位数 |
| --- | --- | --- |
| (0, 0, 0) 起始 | (0.083, 0.006, −0.005) | (0.018, 0.029, −0.021) |
| (0.45, 0, 0) | (0.397, −0.006, −0.027) | (0.449, 0.030, −0.017) |
| (0.65, 0, 0) | (0.649, −0.048, −0.004) | (0.634, 0.009, 0.021) |
| (0.4, 0.2, 0.45) | (0.313, 0.086, 0.222) | (0.411, 0.157, 0.368) |
| (−0.25, −0.15, −0.4) | (0.031, −0.005, −0.140) | (−0.008, −0.009, −0.208) |
| (0, 0, 0) 停步 | (0.041, −0.003, 0.062) | (−0.004, 0.022, −0.004) |

每行取对应指令段后半段，单位依次为 m/s、m/s、rad/s。第 200 次检查点在两档直行时，仅由一对对角足支撑的采样占比为 37/63 和 50/63，前后足交替离地。在 0.45 m/s 段，前足腾空时离地高度的第 95 百分位为 69 和 75 mm，后足仅为 12 和 17 mm。反向和停步段的后足保持接触，前足仍反复抬落。停步段的机身速度接近零，录像仍可见前足小步调整。正向指令恢复了对角节律，后足离地不足、反向跟踪和停步时的落脚仍是后续改进项。

建议将后续常规测试的固定指令范围设为前后 −0.25 到 0.65 m/s、横向 ±0.20 m/s、转向 ±0.45 rad/s。范围来自本轮验证输入，下一轮补齐独立横移、原地转向和反方向对照。每个运动段后半段，实测中位数与指令的逐轴偏差建议不超过 0.15 m/s、0.10 m/s、0.20 rad/s；停步段的平移速度范数中位数不超过 0.08 m/s，转向角速度绝对值中位数不超过 0.10 rad/s。另要求常规回放无摔倒，按地形要求完成路线，并用录像检查落脚。反向组合在这套建议判据下仍未通过前向和横向误差要求。持续大杆量沿用遥控接口上下限，以单独的极端序列记录。

[平地步态与跟踪产物](https://github.com/Mtrya/go2-stride/releases/tag/flat-ground-walking) 包含权重、训练配置、逐轮日志、指令和速度、足端轨迹及跟随录像。解压 `flat-ground-walking.tar.gz` 后，在仓库根目录运行以下命令复放第 200 次检查点。

```bash
MUJOCO_GL=egl uv run --locked go2-mujoco-eval retain-forward/policy-0200.pt --schedule retain-forward/commands.json --metrics-out /tmp/go2-flat-walking.json --trajectory-out /tmp/go2-flat-walking.csv --foot-trajectory-out /tmp/go2-flat-feet.csv --video-out /tmp/go2-flat-walking.mp4
```

固定前向第 200 次检查点还分别跑了开发坡面、台阶和障碍序列。坡面跑到 `x=1.95 m` 时偏离路线后摔倒，台阶停在首级之前，障碍在 `x=0.68 m` 附近摔倒。平地直行时，右后足摆动期离地高度的第 95 百分位约为 25 mm，低于开发台阶的 45 mm 级高。越障课程可从更低的台阶检查前后足能否轮流跨上去，再提高级高。 [复杂地形训练 Issue #8](https://github.com/Mtrya/go2-stride/issues/8)
