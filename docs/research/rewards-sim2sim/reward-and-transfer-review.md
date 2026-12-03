# 主策略续训的奖励与迁移审查

[Issue #61](https://github.com/Mtrya/go2-stride/issues/61) 核对主策略的奖励、控制和验证口径，依据为已发布的平地换向、台阶回放和双模拟器单轴数据。以下所列配置是待对照的训练条件。

## 已有证据

- 固定前进和固定后退均曾在 Genesis 训练后于 MuJoCo 持续运动。固定后退第 200 次检查点在 −0.5 m/s 指令下实测 −0.566 m/s，停止段仍有 0.558 m/s 平移速度。相同配方和种子仅改变符号的对照支持保留当前本体观测、动作约定和速度跟踪作为起点。各奖励项的独立贡献尚无消融数据。 [固定后退与固定前向结果](../../experiments/flat-ground-fixed-reverse.md)
- 加入复杂地形途中停步的配对试验减小了前漂。提高后退指令曝光也能减小前漂。另一项平地正反向初始化的换向续训中，两组能停下却同时失去持续运动，训练 RMSE 接近保持零速度的名义值 0.224 m/s。平衡组后退指令下的前漂在 Genesis 和 MuJoCo 中同向。优先查训练分布和奖励竞争，再测试物理设置变动。 [复杂地形配对试验](../../experiments/rough-terrain-curriculum.md) · [平地换向](../../experiments/flat-ground-direction-switch.md) · [两端单轴记录](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-balanced-commands)
- 25 mm 台阶的右后足曾抬得足够高，接近前缘时下降，触边后始终未前移过线。成功对照曾触边并能在 60 ms 内脱离。45 mm 台阶另有平台落地的失效，延长回合的 CPU 试训在最高级仍缺少出口样本。对这些失效分别记录脚部前移、完整登阶和落地。 [右后足证据](../../experiments/stair-terminal-diagnostics.md) · [平台出口曝光](../../experiments/stair-exit-training.md)

## 奖励与物理口径

| 当前代码 | 审查结果 |
| --- | --- |
| `env.py` 的线速度与偏航指数跟踪，以及 `directional_progress` | 指数跟踪和带符号进度公式对正负指令使用相同形式。进度项在目标方向饱和，在零指令时为零。按指数分母 0.25，单轴 ±0.25 m/s 若维持静止，仍可取得 77.9% 的最大线速度跟踪奖励。同时站姿、动作变化和力矩惩罚也参与权衡。该算式说明轻指令下信号可能偏弱。它无法单独确定哪个项造成停滞。 |
| `env.py` 的足腾空、对角支撑、力矩与动作变化 | 腾空奖励以竖向净力判定触地，只在运动指令足够大时奖励触地前的腾空时长。对角奖励只在平地且直向指令较大时生效。两者没有直接约束末级前缘的净空和触边时序；力矩与动作变化项可能使长期静止有成本优势。没有消融可判定这些项冗余。 |
| `env.py` 的零指令跟踪与终止 | 零指令通过现有速度跟踪、姿态与平滑项约束。目前没有按支撑接触抑制足滑的奖励。小幅脚部碎步与机身速度接近零可以同时存在，验收须保留足端时序和录像。Genesis 看机身倾斜与竖向机身接触力并在课程中结算；MuJoCo 用倾斜或实际外部躯干碰撞，另记路线、四足清障与整段存活。 |
| `robot.py`、`env.py` 的模型核对及 `mujoco/sim.py` 的 PD | 同一固定 Menagerie 模型，控制周期 20 ms、物理步 2 ms，默认关节增益 40 / 1。Genesis 读回阻尼、关节静摩擦损失、转动惯量、力矩边界、质量、名义姿态和足球几何并与 MuJoCo 模型做校验。训练在建场时为每环境采样一个 0.75–1.25 的脚部摩擦倍率，四足共用；评估沿用场景原始碰撞参数。相同参数仍需用同权重轨迹核对实际接触与速度。 |

[Genesis 训练奖励与状态](../../../src/go2_stride/genesis/env.py) · [Go2 默认增益](../../../src/go2_stride/robot.py#L47) · [MuJoCo 扭矩限幅与积分](../../../src/go2_stride/mujoco/sim.py#L249)

Genesis 官方平地例程同样采用分母 0.25 的指数跟踪并惩罚高度误差和动作变化，可作实现核对。Rudin 等的 legged_gym 将足腾空项限于非零线速度指令，另有零速时的站姿损失。Walk These Ways 分别使用带足部接触相位的速度与力约束、摆动高度以及滑移项，支持把本项目的支撑滑移与摆动净空作为独立量。HIM 在训练中随机化摩擦、PD、延迟、质量等，目标含真实机器人迁移。当前双模拟器已能重现部分同向误差，先保留已校验的名义动力学开展奖励对照。 [Genesis Go2 例程](https://github.com/Genesis-Embodied-AI/genesis-world/tree/main/examples/locomotion) · [Rudin 等原文](https://proceedings.mlr.press/v164/rudin22a.html) · [训练奖励实现](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py#L798-L828) · [Walk These Ways，第 III 节](https://arxiv.org/pdf/2212.03238) · [HIM，第 3.4 节](https://arxiv.org/html/2312.11460v3)

## 后续配对

1. **保持指令强度对照单一变量。** 先纳入 #70 的同预算结果。若较大的运动指令仍不能稳定换向，用同一平地配置、种子和初始化设计只改变线速度跟踪分母的对照。先测 0.25 与 0.16，其余奖励与采样占比一致。检查 ±0.4、低速度指令与停步，报告两个方向的绝对误差、停止后机身速度及足端碎步。运动保持并改善两个方向时才进入地形。 [当前幅值对照 #70](https://github.com/Mtrya/go2-stride/issues/70)
2. **只对台阶测试后足净空。** 采用 #56 的局部地面参考和前移区间，新增项默认权重设零。对照和改动共用同一初始权重、种子、课程与训练终点，比较台阶通过、触边解除、落脚与平地支撑滑移。单纯提高摆动高度且无通过改善时，舍弃该项。 [后足净空短评](stair-hind-foot-clearance-reward.md) · [已完成的 CPU 配对](../../experiments/stair-hind-foot-clearance-training.md)
3. **用同一脚本核对实测物理差。** 对最终候选在 Genesis 用摩擦倍率 1、MuJoCo 用原场景、同姿态和同指令做名义对照，分别给出符号误差、首次接触、侧界、姿态和终止。必要时在训练独立对照中只改变摩擦随机化，其它动力学参数固定。最终独立验收使用同一份权重、预留地形及手柄实演。 [主策略 #26](https://github.com/Mtrya/go2-stride/issues/26) · [独立验收 #27](https://github.com/Mtrya/go2-stride/issues/27)
