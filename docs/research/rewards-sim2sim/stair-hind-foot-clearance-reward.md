# 25 mm 台阶后足净空奖励短评

[Issue #56](https://github.com/Mtrya/go2-stride/issues/56) 为下一轮训练选择一个干预。失败回放的右后足在 3.060 s 抬到 0.142 m，但在末级前缘前已下降，3.098 s 触边后持续贴在相邻两级台阶之间。成功对照在更低的位置触边，在 60 ms 内继续上抬前移并脱离。两次单独的回放把可观测差异定位到足端净空与前移的时序。接触后抬升的命令来源及因果效果仍需训练对照。 [2 ms 碰撞与轨迹](https://github.com/Mtrya/go2-stride/releases/tag/right-rear-last-tread)

## 两个原始方法

| 方法 | 净空参考与生效条件 |
| --- | --- |
| Unitree Go2 MJLab | 粗地形从足端射线得到局部地表净空；平地版用足端世界 Z 减环境原点 Z。净空偏离 0.10 m 的绝对值乘足端世界 XY 速度范数，按足求和。配置在指令线速度范数与绝对偏航速度之和超过 0.1 时启用。该项无接触掩码，因此滑动支撑足也可能产生损失。支撑滑移另有接触条件的损失。 |
| Solo12 原始论文 | 在平地以固定足端 Z 高度为目标。高度差平方乘 XY 速率的平方根。在静止接触时权重接近零，摆动中段的权重通常较大。方程无显式接触条件；支撑时抑制滑移是另一项惩罚。论文报告了实体四足的控制实验。 |

[Unitree 函数](https://raw.githubusercontent.com/unitreerobotics/unitree_rl_mjlab/main/src/tasks/velocity/mdp/rewards.py#L122-L151) · [Unitree Go2 配置](https://raw.githubusercontent.com/unitreerobotics/unitree_rl_mjlab/main/src/tasks/velocity/config/go2/env_cfgs.py) · [净空参考与默认参数](https://raw.githubusercontent.com/unitreerobotics/unitree_rl_mjlab/main/src/tasks/velocity/velocity_env_cfg.py) · [Solo12 论文及公式](https://pmc.ncbi.nlm.nih.gov/articles/PMC10366154/#Sec8)

## 首选对照

先测试**向末级前移时的局部净空不足惩罚**。在开发台阶上，仅对收到前进指令、向前摆动且接近上一级前缘的两个后足生效。用当前球心前方一个球半径处的局部高度做参考，球底低于该高度加小余量时才惩罚，乘有上限的正向世界 X 足速。对照与变更组保持同一权重起点、地形、指令、训练终点、训练预算和种子，第一轮仅改变这一个奖励项。这样可以检验足端能否把已有抬升维持到前移越过边缘。碰撞后的再抬脚可以作为下一轮独立干预。

Genesis 已有后足小腿 link 索引、与 Menagerie 核对过的碰撞球偏移和半径，以及解析地形函数 `TerrainCurriculum.height_at`。用 link 的世界位姿和同坐标约定下的球心偏移得到球心，用连续控制步的球心差分计算前向足速，重置时清除差分状态。球底高度为球心 Z 减半径。以当前点和前移一个半径的探点同时查询，只对上升高度差启用；可复用训练侧当前基于竖向净接触力的近似支撑掩码。它对立面接触不敏感，诊断仍用 MuJoCo 每物理步的真实碰撞对象核对。所需地形真值和足端状态只进入训练奖励，主策略 Actor 继续使用本体观测。 [Genesis link 位姿接口](https://genesis-world.readthedocs.io/en/latest/api_reference/engine/entity/rigid_entity/rigid_entity.html)

如果净空上升但右后足仍未前移过线、触边持续时间和四足通过率也没有改善，便不支持保留这一奖励。用同一开发台阶回放报告触边前球底高度、边缘后首次前向落脚和碰撞持续时间。用同一平地权重评估流程对照速度跟踪、停步、支撑时足端水平滑移、摆动期拖脚和对角小跑，并以录像复核步频和落脚。 [训练主单 #26](https://github.com/Mtrya/go2-stride/issues/26)

训练设置、触边状态与跨地形结果见 [后足净空惩罚 CPU 对照](../../experiments/stair-hind-foot-clearance-training.md)，原始观测过程见 [台阶末端诊断](../../experiments/stair-terminal-diagnostics.md)。
