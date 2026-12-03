# 复杂地形课程与指令分布

整理 [#60](https://github.com/Mtrya/go2-stride/issues/60) 的文献与代码讨论，供 [主训练 #26](https://github.com/Mtrya/go2-stride/issues/26) 设计独立对照。

| 原方法和设置 | 对 Go2 Stride 的影响 |
| --- | --- |
| Rudin 等在连通地块用位移自动升降难度，走过半个地块升档，回合位移小于目标速度所需距离的一半降档，最高级成功后重新随机分配难度。 | Go2 的通道有路线方向和侧边界，先确认训练和评估的路线完成判据一致，再用各级到达率判断是否需要调整升降档或加入复习。 [论文 §3.1](https://arxiv.org/html/2109.11978#S3.SS1) · [作者实现](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py) |
| Margolis 等对 MIT Mini Cheetah 在前向速度与偏航速度的联合网格上统计跟踪成绩，满足阈值后扩到邻域。 | 先从当前平地能执行的正负速度建立按方向、幅值和停步分段的轨迹证据，再加低速、侧向和多轴组合作为独立扩展。整批 RMSE 会混合这些表现。 [论文 §III-D](https://arxiv.org/html/2205.02824#S3.SS4) |
| Hoeller 等从不同高度的箱台顶部开局训练下降，使用定时位置目标和独立的下降策略。 | 可借用平台上方初始状态检查 45 mm 离台曝光，继续用单 Actor 和速度指令。正式回放仍从原场景地面入口开始，分别查四足登阶、离台和整段存活。 [论文 §IV-B.2](https://arxiv.org/html/2306.14874#S4.SS2.SSS2) |
| Cheng 等在粗地形训练以航点方向的速度投影构造过障回报，由深度学生估计所需方向。 | 位置成功与速度跟踪可分别衡量。Go2 的侧边界用于评估路线和课程升降档，实际控制指令仍由操作者决定。 [论文 §3.1](https://arxiv.org/html/2309.14341#S3.SS1) |

## 与现有证据的关系

- 复杂地形续训中的前漂随反向曝光提高而减小。单向专家进行平地正反向切换续训时，两种初始化却都退化到长时四足支撑。提高非零指令下限至 0.30 m/s 后，实际采样符合设定，四个检查点仍未恢复移动。优先设计单一奖励变量的对照，并沿用两种顺序的速度命令和足端记录。 [复杂地形采样](../../experiments/rough-terrain-curriculum.md) · [平地换向](../../experiments/flat-ground-direction-switch.md) · [幅值下限对照](../../experiments/flat-ground-motion-band.md)
- 障碍回放在旧训练边界内、在评估通道外，致使同一位姿产生不同的升档与通过结论。路线判据已通过独立工单对齐，旧版和新版的过线计数应按对应的场景规则解释。 [路线判据修复 #68](https://github.com/Mtrya/go2-stride/issues/68)
- 延长台阶结算线后，低级台阶出现更多平台远端曝光，45 mm 仍无回合到达旧结算线。先验证高平台初始状态可采到下沿接触，再开展逐样本的落地对照。 [台阶出口配对实验](../../experiments/stair-exit-training.md)
