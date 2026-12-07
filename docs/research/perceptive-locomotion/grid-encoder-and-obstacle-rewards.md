# 高程网格、编码融合与高障碍越障奖励设计

[Issue #402](https://github.com/Mtrya/go2-stride/issues/402) 面向 [#371](https://github.com/Mtrya/go2-stride/issues/371) 的当前瓶颈（125–130 mm 离散障碍无界内通过、通过与否对起步时序敏感、跨主机在 11.22 s 后分歧）核对前视感知四足 RL 的代表论文与官方实现。早期的前视输入与融合假设见 [前视高度输入与本体融合](forward-height-and-fusion.md)；本文补充采样网格、编码结构、高障碍奖励与鲁棒性训练四块，并给出按优先级排序的改造清单。

## Go2 Stride 现状基线

- 网格：#371 工作分支 `configs/full-speed-perceptive.toml` 用 7×5 = 35 点理想高程，前向 x ∈ [+0.12, +0.96] m（行距 0.14 m），侧向 y ∈ [−0.28, +0.28] m（列距 0.14 m）；仅覆盖质心前方，机腹正下方与后足区域无采样。Go2 髋关节位于质心前后 ±0.1934 m（Menagerie `go2.xml`），站姿下后足恰在质心后方。
- 编码：35 点展平后由 MLP 压到 24 维，与本体观测融合。
- 已核实的失败点：125/130 mm 固定最高档 Genesis 累计通过 5/0 次对 96+ 次失败；首次接触前前足底离障碍顶面中位差 88–99 mm；同一速度改变起步等待时长即可从通过变为出界或摔倒；本机 17.32 s 通关的路线跨主机 11.22 s 后分歧。

## 采样网格与覆盖

| 实现 | 网格与覆盖 | 对 Go2 Stride 的影响 |
| --- | --- | --- |
| [legged_gym](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py)（Rudin CoRL 2021 官方代码） | `measured_points_x` 17 点 × `measured_points_y` 11 点 = 187 点，间距 0.1 m，覆盖 x ∈ [−0.8, +0.8]、y ∈ [−0.5, +0.5] m，绕质心并随偏航旋转；高程观测噪声 0.1 m、观测缩放 5.0（`legged_robot_config.py` L54–55、L162、L175）。 | 环绕式网格同时覆盖前方、机腹与后足，采样密度 0.1 m 约为障碍特征尺寸的量级。当前 7×5 网格起点 +0.12 m，后足清障所需的机腹/后方信息为零。 |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/core/velocity/velocity_env_cfg.py)（legged_gym 的官方后继） | `GridPatternCfg(resolution=0.1, size=[1.6, 1.0])`、`ray_alignment="yaw"`，即同一 17×11 网格；`height_scan` 观测加 ±0.1 m 均匀噪声并 clip 到 (−1, 1)。 | 上游沿用同一网格并默认加噪，说明 0.1 m 网格 + 噪声是这类策略的成熟工作点。 |
| [Cheng 等， Extreme Parkour（ICRA 2024）](https://arxiv.org/html/2309.14341) | scandots 12×11 = 132 点，间距 0.15 m，前偏覆盖 x ∈ [−0.45, +1.2]、y ∈ [−0.75, +0.75] m（官方代码 `a1_parkour_config.py` 继承的 `legged_robot_config.py` L161–162）。A1 机身长 0.4 m，前视最远 1.2 m ≈ 3 个身长。 | 前偏网格是为"提前量"服务：越障前需要足够预览距离规划起跳。当前网格最远 0.96 m，在 2 m/s 时约 0.48 s 预览；若提高速度上限或障碍更高，预览窗口应同步加长。 |
| [Miki 等， Science Robotics 2022](https://arxiv.org/html/2201.08117) | 不用机身网格，而在每只足周围取环形采样：每足 {6, 8, 10, 12, 16} 点、半径 {0.08, 0.16, 0.26, 0.36, 0.48} m，4 足共 208 点（正文 Observation 表）。 | 足端环形采样直接覆盖"下一步会踩在哪里"，对落脚选择最相关；代价是样本更多。可作为网格加密之外的第二种覆盖方案。 |
| [Zhuang 等， Robot Parkour Learning（CoRL 2023）](https://arxiv.org/html/2309.05665) | 策略不输入高程图；特权观测为障碍抽象（`engaging_block` 类型与几何、`sidewall_distance`、`robot_config`、`base_pose`，`a1_field_config.py` L10–15），再从深度图蒸馏。 | 当障碍集合可枚举时，障碍抽象比稠密高程更省样本；但不适用于任意几何，与本项目"真崎岖地形泛化"目标不符，仅作对照。 |

## 编码与融合

| 实现 | 结构 | 对 Go2 Stride 的影响 |
| --- | --- | --- |
| [Miki 等](https://arxiv.org/html/2201.08117) | 门控递推信念编码器：本体与带噪外感受特征经 RNN 得到中间状态 b′，注意力门控 α = σ(g_a(b′))，最终信念 b = g_b(b′) + l_e ⊙ α（正文 Gated Encoder 一节）。教师-学生两阶段，学生用行为克隆 + 信念重构损失训练。 | 门控让网络自行决定"信前视多少"，感知失效时平滑退化为纯本体。当前 MLP 拼接融合没有这一机制，前视噪声会直接进入动作。 |
| [Cheng 等](https://arxiv.org/html/2309.14341) | 教师直接吃 scandots；学生用 convnet-GRU 管线从深度图蒸馏（DAgger + 混合教师学生 MTS 防分布漂移，§3.3）。 | 2D 卷积保留台阶边缘的空间邻接；GRU 记忆扫过腹下的障碍。这两点正是当前 35→24 展平 MLP 丢掉的信息。 |
| [Hoeller 等， ANYmal Parkour（Science Robotics 2024）](https://arxiv.org/html/2306.14874) | 分层：多个技能策略（走/跳/攀/蹲）+ 高层导航选择 + 感知模块。感知用多分辨率 3D 体素重建，自回归反馈能记住此前可见、当前被遮挡的区域（如蹲下钻桌时记住桌面，正文 Results）。 | 分层与本项目单一策略交付不符，但"自回归记忆补全被遮挡障碍"直接支持 #368 的递推方向；高程图无法表达垂直面与悬空结构是其实证动机。 |
| [Rudin 等， IROS 2022（arXiv:2209.12827）](https://arxiv.org/html/2209.12827v1) | 端到端位置目标策略，地形测量随本体采样；稀疏终点任务奖励 + 探索偏置 + 停滞惩罚（§II-B），跳跃、攀爬、绕障涌现。 | 任务与惩罚解耦的层级奖励结构值得借鉴：只要终点达标，策略可自由优化路径与步态，不受速度跟踪形状约束。 |

## 高障碍越障的奖励与约束

| 实现 | 机制 | 对 Go2 Stride 的影响 |
| --- | --- | --- |
| [legged_gym](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py) | `_reward_stumble`：足端水平接触力 ‖F_xy‖ > 5·\|F_z\| 时罚（"Penalize feet hitting vertical surfaces"，L895），默认 scale −0.0 关闭。 | 检测"踢到竖直面"的成熟判据，当前 #371 的首碰缺口证据恰好是这类碰撞。 |
| [extreme-parkour 官方代码](https://github.com/chengxuxin/extreme-parkour/blob/master/legged_gym/legged_gym/envs/base/legged_robot.py) | `feet_stumble`：‖F_xy‖ > 4·\|F_z\|，scale −1（L1272）。`feet_edge`：足端接触落在边缘 5 cm 掩码内则罚，scale −1，且仅在课程等级 > 3 时启用（L1278）。 | stumble 阈值 4× 比 legged_gym 的 5× 更严且默认开启；边缘惩罚按课程等级门控，避免在低难度上过度保守。 |
| [extreme-parkour 奖励门控](https://github.com/chengxuxin/extreme-parkour/blob/master/legged_gym/legged_gym/envs/base/legged_robot.py) | 按地形类别门控：姿态（upright）惩罚仅在 `parkour_step`（env_class 17）启用、其余类别置零；竖直速度惩罚在 `parkour_step` 全额、其余类别减半（`_reward_orientation`、`_reward_lin_vel_z`，L1237–1248；地形类别见 `terrain_dict`）。 | 直接回答"高度/姿态惩罚是否压制跃起"：Cheng 等在跳跃类地形（hurdle/gap/parkour）上完全放开姿态约束、减半竖直速度惩罚，而在上台阶类保留。当前 Go2 Stride 的 `upright = 0.7`、`base_height = 3.0`、`vertical_velocity = 0.4` 在 `env.py` L714–716 对所有环境全局生效，对 125–130 mm 障碍需要的抬头跃起是反向压力；而同文件 L740/L745 的净空代价已按 `_stair_indices` / `_obstacle_indices` 门控，类别门控的基础设施现成。 |
| [Zhuang 等](https://github.com/ZiwenZhuang/parkour/blob/main/legged_gym/legged_gym/envs/base/legged_robot_field.py) | 软穿透训练：体积采样点穿透深度/体积 × 速度计入惩罚（`_reward_penetrate_depth/volume`，L503–516），蒸馏阶段再改硬约束；跳跃条件奖励 `_reward_jump_x_vel_cond`（抬头 pitch < −0.75 rad 时奖励前向速度，clip 1.5 m/s，L570）与 `_reward_sync_legs_cond`（跳跃时后腿动作对称，L587）。 | "先软后硬"让跳跃探索期不被碰撞惩罚卡死；跳跃期条件奖励提供了除全局 shaping 外的定向激励方式，与 #370 已验证的"限定速度段施加步态约束"同构。 |
| [Cheng 等](https://arxiv.org/html/2309.14341) §3.1 | 任务奖励与惩罚解耦：稀疏终点奖励 + 探索偏置 + 停滞惩罚；另设 `feet_edge` 边缘净空罚（Eq. 3，5 cm 内接触即罚）。 | 解耦结构下，越障时减速、绕行、跳跃都不再与跟踪惩罚冲突；对照实验显示去掉内积跟踪的版本在台阶地形只会"碰撞重试"。 |

## 鲁棒性与跨主机裕度

- [Miki 等](https://arxiv.org/html/2201.08117)：训练期按 60% / 30% / 10% 抽取三档噪声条件——名义噪声、整足坐标偏移（模拟定位漂移/形变地面）、逐点大噪声（模拟遮挡/建图失败，近似失明）；再把地形分区加偏移模拟特性突变，噪声幅度本身进课程（正文 Noise Model 一节）。门控信念编码器据此学会在感知退化时转向纯本体。
- [legged_gym / Isaac Lab](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/core/velocity/velocity_env_cfg.py)：高程观测默认加 0.1 m 噪声并 clip，作为标准训练配置。
- [Cheng 等](https://arxiv.org/html/2309.14341) §4.1：部署期固定深度延迟 0.08 s、本体延迟 0.016 s 以消除抖动；蒸馏用 DAgger + MTS 防止学生分布漂移。
- 对 Go2 Stride：跨主机分歧与"仅特定等待时长能过"的脆弱性，指向训练分布对接近时序覆盖不足。Miki 的缺失/噪声课程 + 起步相位随机化是对症方案；#368 已有的固定短遮蔽复核条件（120 mm、0.12/0.30 s）可直接作为判据。

## 改造清单（按优先级）

1. **前视网格加密并扩展到机腹/后足与更宽侧向。** 改变"7×5、0.14 m 间距、仅前方即足够"的假设；针对 130 mm 障碍首碰缺口 88–99 mm、后足清障无信息、边缘样本稀疏。建议间距 ≤0.10 m，覆盖 x ∈ [−0.4, +1.1]、y ∈ [−0.45, +0.45]（约 16×10 = 160 点），或先在现 7×5 前窗外补机腹短窗。最小对照：同一权重起点仅换网格，比较 115/125/130 mm 固定路线通过率与首触前足端轨迹。
2. **按地形类别门控放宽越障惩罚并开启 stumble。** 改变"base_height / upright / vertical_velocity 全局惩罚"的假设；针对抬头跃起被压制、首碰缺口过大。在离散障碍与高台阶类环境中把姿态惩罚置零或减半、竖直速度惩罚减半，同时加入 ‖F_xy‖ > 4·\|F_z\| 的 stumble 罚；`env.py` 已有 `_stair_indices` / `_obstacle_indices` 门控先例，改动面小。最小对照：同起点两支，比较 Genesis 130 mm 完成率与首碰前俯仰角、足端抬高。
3. **训练期高程噪声/缺失课程 + 起步相位随机化。** 改变"理想高程输入"的假设；针对跨主机分歧与起步时序敏感。按 Miki 60/30/10 三档抽噪声条件，并随机化障碍起步等待时长。最小对照：固定 120 mm 短遮蔽条件（0.12/0.30 s，#368 基线）与完整视野的通过率对比。
4. **编码器升级：2D CNN（保留网格邻接）+ 递推记忆。** 改变"35 点展平 MLP 足够"的假设；针对窄障碍边缘丢失与掠过腹下障碍无记忆，同时服务 #368 的递推稳定性。最小对照：同数据同预算，35→MLP 与 网格→CNN(+GRU) 两支，比较 115/125 mm 通过率与遮蔽条件表现。
5. **（评估后决定）世界系方向内积跟踪。** `r = min(⟨v, d̂_w⟩, v_cmd)` 替代或补充体系速度跟踪（Cheng Eq. 1–2）；针对绕障时的侧向串轴。风险：影响全速度段跟踪主交付，需在平地验收不回退的前提下单独评估。

前四项相互独立，可分别以最小对照进入 #371 下一轮 Colab 实验；第 5 项涉及主交付指标口径，建议先在平地复跑确认无回退再决定是否并入。
