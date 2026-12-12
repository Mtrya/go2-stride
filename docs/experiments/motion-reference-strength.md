# 加强运动动作约束，能否找回普通路线并保住三挡？

**找回了部分路线，但三挡退步，保留发布 0400。** 运动约束系数从 8 提到 32，入选的仍是第 700 次更新。原有通过项从 18/22 回升到 20/22，三挡四种起步从 15/16 降到 10/16，五档直行从 18/20 降到 15/20。两轮都能冲上坡顶，新策略在下平台时机身触地。更接近教师给出的关节目标，仍不足以保证走完同一条路线。

[三挡同步录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-strong-motion-cruise.mp4) · [站姿与慢走近景](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-strong-motion-posture.mp4) · [三视角变速停步](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-strong-motion-gait.mp4) · [权重与复跑包](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-strong-motion.tar.gz)

## 问题与判据

[高速越障换教师](crossing-action-reference.md)后，入选的 700 把三挡直行提高到 15/16，五档直行达到 18/20。原有通过项却只保住 18/22。在仍用发布 0400 教动作的五条路线，700 相对发布版的关节目标误差从换教师前同一时点的 18.2 增至 24.1 毫弧度。即使旧能力仍有标签，共享策略的输出也会变化。

[#649](https://github.com/Mtrya/go2-stride/issues/649) 检验加强整个运动约束能否既减小偏移又找回普通路线。两类运动标签同时加强，只能判断这项损失的整体作用。把同一状态下的动作和整条路线的通过情况逐项对齐。

- **动作偏移。** 600、700、800 与上轮相同更新逐对比较。在五条标签未变的路线，相对发布 0400 的关节目标均方根差中位数至少两次减小才认为约束达到了这个目的。
- **实际收益。** 原 20 个开发通过项加下台阶、变速停步，要保留至少 19/22。三挡等待 0.60 s 的四地形须 4/4，四种等待至少 14/16，五档直行至少 17/20。相对上轮，允许两套直行各少过一条来换回普通路线。站立和再起立各自末秒全程四足着地，前后小腿角差均较发布版缩小至少 25%。极端输入、停步和前脚拖滑另列。
- **选权。** 沿用 [#617](https://github.com/Mtrya/go2-stride/issues/617#issuecomment-7648827579)。只看开发集，依次优先保留项多、三挡四地形通过多、开发总分高、站立与再起立两个相对角差中较大的那个更小，平手取较晚者。只给选中者补等待 0、2、3 s 三种起步和五档直行。只有保住 22/22 且三挡 4/4 才复核预留。发布仍需满足预留、步态和跨机复核要求。

## 干预

[早期离线约束实验](genesis-stop-anchor.md)中，动作保持系数 32 比 8 减小了运动偏移，停稳反而更难。这里选同样的跨度来区分两种结果。训练是在线 PPO，离线实验的效果大小不能直接套用。[Schmitt 等第五节](https://arxiv.org/pdf/1803.03835)在 DMLab 中观察到，固定的模仿权重会让学生后期难以超过教师。因此还要看教师本身未通过的路线。

从[主分支 95f37de](https://github.com/Mtrya/go2-stride/commit/95f37de3e3663e44dcb69d2984b6c5350619893d)启动。与上轮相比，77 个训练输入文件逐字节相同，训练命令只把 `--moving-reference-weight` 从 8 改为 32。所有非零指令仍共享一个损失分母。非平地直行、纵向指令至少 0.90 m/s 时，目标来自宽速度 800。其余非零指令的目标来自发布 0400。保持上轮平地站稳标签、系数 1 和名义站姿代价。教师只看学生的步前观测，运行时只有一份学生策略。

[配置](../../configs/perceptive-terrain-hardening.toml)保留种子 1、八档越障速度 0.35–1.20 m/s、三份障碍布局、四份碎块布局和 Kp、Kd 独立 ±10% 随机化。两次训练均从发布 0400 重新开始，Actor 输入统计冻结，Critic 统计更新。Colab Tesla T4 资格检查用 416 环境 × 24 步 × 32 次，用时 57.21 s。

正式训练 1,024 环境 × 24 步 × 800 次，19,660,800 步，用时 2,208.24 s。两次运行的首轮采样与对应对照逐字段核对，指令、地形、回报、跟踪误差、标签数与跌倒数一致。训练共用 16,344,110 个运动标签，其中 2,557,952 个来自宽速度教师，另有 1,655,140 个平地站姿标签。逐轮按指令统计核对了切换数量，四类地形每档至少有 139,614 个指令步。实际 Kp 为 36.002–43.995，Kd 为 0.9000–1.0997。全部八份权重按源端摘要核对，三个候选的 Actor 统计均与起点相同。

训练端为 Python 3.13.18、Genesis World 1.5.0、PyTorch 2.15.0+cu132。验收端为 Linux CPU、Python 3.13.11、同版 PyTorch（禁用 CUDA）、MuJoCo 4.1.0、Mesa llvmpipe。沿用原始开发场景、碰撞参数和评分。台阶保持标准入口的几何，未启用试验性的连续顶面。

## 实际找回和丢失的路线

| 系数 | 更新 | 原有通过项保留 | 开发 | 三挡等待 0.60 s | 下台阶 | 变速停步 | 极端输入 | 开发常规项跌倒 |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| 8 | 600 | 17/22 | 16/21 | 3/4 | 未过 | 通过 | 未过 | 高速冲坡 |
| 8 | 700 | 18/22 | 17/21 | 4/4 | 未过 | 通过 | 未过 | 无 |
| 8 | 800 | 15/22 | 14/21 | 3/4 | 未过 | 通过 | 通过 | 高速冲坡 |
| 32 | 600 | 19/22 | 17/21 | 3/4 | 通过 | 通过 | 通过 | 无 |
| 32 | 700 | 20/22 | 18/21 | 3/4 | 通过 | 通过 | 通过 | 高速冲坡 |
| 32 | 800 | 17/22 | 15/21 | 3/4 | 通过 | 通过 | 通过 | 高速急转 |

- 新的三份都保住了前推恢复和下台阶。下行指令 0.34 m/s，终点 1.96 m，三份末帧 x 分别为 2.162、2.216、2.041 m。下行评分窗口的纵向速度 RMSE 为 0.126、0.111、0.105 m/s。
- 两轮入选的 700 相比，开发集恢复前推、碎块变指令和 0.90 m/s 直行组，丢掉常规台阶和高速冲坡。新 700 的常规台阶已走完，接近和向左斜行的纵向速度 RMSE 为 0.163 和 0.161 m/s，都超过 0.15 m/s 上限。离散障碍停步仍失败，评分窗四足同时接触比例为零，抬脚 10 次。
- 600 的常规台阶也已走完，失败在中途停步，四足同时着地占 42%，抬脚 4 次。800 还丢失低摩擦、碎块变指令和直行组。见 `evaluation/selection.json`、各候选的 `dev/summary.json` 和 `extras/summary.json`。

新 700 的保留数最高。三份都未满足预留触发条件，未跑预留。按[团队提出的较宽触发建议](https://github.com/Mtrya/go2-stride/issues/617#issuecomment-7653160338)复核也不会改变本轮决定。700 达到 20/22，仍有新增跌倒，三挡和五档均未达线。

### 高速冲坡过线后跌倒

![同一台机器人在 2.40、2.52、2.60、2.68 秒从平台末端向下跑，最后一帧机身前端落地。](assets/motion-reference-strength/ramp.jpg)

700 以 2.8 m/s 指令冲坡。平台在 x = 3.85 m 结束，落差约 0.169 m。2.40 s 机身到 x = 3.815 m，俯仰角 2.6°。2.54 s 已过 4.20 m 终点。2.68 s 到 x = 4.585 m，俯仰角 39.7°，前向实速从上一帧的 2.38 急降到 0.66 m/s。此时重力投影 z 仍为 −0.732，触发[跌倒判据](../../src/go2_stride/mujoco/eval.py)的是机身与地面接触。重放最后一帧，在 `floor` 和 `base` 之间读到 −1.4 mm 的接触间距。

作为对照，600 在 2.68 s 已到几乎相同的位置 x = 4.582 m，俯仰只有 15.7°，两前脚着地，未触发跌倒。两份权重都能跑上坡，差别出在离开平台时。图取自 `evaluation/0700/dev/ramp-sprint-through/failure.mp4` 的第 120、126、130、134 帧，另跑原入口核对了三份逐帧 CSV。

### 三挡与五档直行

三挡为 1.00 m/s。等待 0、0.60、2、3 s 后向前走 8 s，表中列出通过的等待时长。两轮同为入选 700。

| 运动系数 | 上下台阶 | 离散障碍 | 连续起伏 | 碎块 | 合计 |
| ---: | --- | --- | --- | --- | ---: |
| 8 | 全部 | 0、0.60、3 | 全部 | 全部 | 15/16 |
| 32 | 全部 | 0、0.60、3 | 0.60、3 | 3 | 10/16 |

少过的五条都在高度场。连续起伏等 0 或 2 s、碎块等 0、0.60 或 2 s，末秒 50 个采样点全部检出同足相反法向。另有两轮都未过的障碍等待 2 s，系数 8 是越过侧边界，32 是留在赛道内，末帧 x 只有 0.953 m，未到 2.65 m 终点。

固定等待 0.60 s，每档四地形。三挡与上表的 0.60 s 重合，0.90 m/s 与开发直行组重合。各列为通过条数，不能把两套直行当成独立样本。

| 策略 | 0.75 m/s | 0.90 m/s | 1.00 m/s | 1.10 m/s | 1.20 m/s | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 发布 0400 | 2 | 4 | 2 | 2 | 2 | 12/20 |
| 宽速度 800 | 2 | 3 | 4 | 3 | 3 | 15/20 |
| 系数 8，700 | 4 | 3 | 4 | 4 | 3 | 18/20 |
| 系数 32，700 | 3 | 4 | 3 | 3 | 2 | 15/20 |

新 700 的台阶和障碍各 5/5。相比旧 700，找回碎块 0.90 m/s，丢掉碎块 0.75、1.00、1.10 m/s 和连续起伏 1.20 m/s。两版均未过碎块 1.20 m/s。新 700 的五次失败均未跌倒或提前出界。

[同步录像第二段](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-strong-motion-cruise.mp4)下排可看到 1.00 m/s 碎块上的分歧。新 700 的右后足的球心在试次 2.888 s 刚进入接触，2.898 s 检出对顶，球心已低于当地表面 1.06 mm。到终帧机身 x = 2.161 m，末秒净前进 1.0 mm，终点在 3.20 m。对应 `speed-panel/student/rubble-1.00`。

## 关节目标更接近教师了吗？

运动标签误差在训练最后 100 次更新中从 0.001490 降至 0.000870，站姿误差却从 0.001943 升至 0.004144。这里是各自采样状态上的动作均方误差，来自 `training-pair.json`。要消除学生走到了不同位置的影响，还需在同一批状态上重算。

### 两批固定观测

同一帧观测分别送给两轮学生和教师。用训练时共同的动作缩放与名义关节角换算目标，对一条路线上的所有运动帧和 12 个关节求均方根差，再取路线中位数。闭环通过情况来自各份权重自行控制的回放，同观测误差只描述已给定状态下的动作。

- 发布 0400 留下九条开发路线的 3,900 帧。逐帧重算发布版目标与记录完全一致。台阶、碎块、前推、低摩擦和高速急转共 2,300 帧，目标取发布版。高速急转中的高速直行在平地，按分工仍取发布版。
- 余下四条是 0.90 m/s 直行，共 1,600 帧，每条先站 0.60 s 再行走 8 s。核对速度轨迹与原开发记录一致。这里目标取宽速度 800，同时量出相对发布版的变化。把每条路线的 400 × 12 个目标排成向量，以发布版为原点，学生与宽速度教师的变化分别记为 $s$ 和 $w$。投影系数 $a=(s\cdot w)/(w\cdot w)$ 描述沿两位教师差异方向走了多远，另列 $s-aw$ 的均方根。投影系数 1 只表示沿该方向的分量相同。
- 再用宽速度 800 自己通过的 13 条三挡路线，共 5,200 帧，反映学生到了教师走过的状态时能否做出相近动作。按[上轮的分段](crossing-action-reference.md#教师标签学到了多少)列出首触前、越障段与全程。这里只覆盖教师成功的路线。

![三次更新中，仍由 0400 指导的五条路线目标误差全部缩小，700 找回碎块和前推，却失去台阶。](assets/motion-reference-strength/paired-motion.png)

**五条未换标签的路线，15 组同更新配对都更接近发布 0400。** 三个时点的路线中位数从 22.6、24.1、24.8 降到 15.9、15.5、15.9 毫弧度，达到预定的动作偏移判据。前推三次都恢复。常规台阶三次都未通过，700 的台阶误差从 31.2 降到 19.1 毫弧度，反倒失去了这项。

下表为系数 8 / 32 的路线中位数。除投影系数外，单位均为毫弧度。

| 更新 | 0.90 对发布版 | 0.90 对宽速度教师 | 投影系数 | 正交分量 | 三挡对宽速度教师 | 其中首触前 | 其中越障段 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 600 | 33.5 / 27.9 | 49.7 / 48.4 | 0.353 / 0.336 | 22.4 / 16.1 | 47.6 / 44.6 | 42.2 / 39.2 | 47.1 / 41.8 |
| 700 | 34.4 / 28.1 | 46.9 / 45.8 | 0.390 / 0.360 | 22.0 / 14.1 | 46.8 / 42.2 | 38.2 / 37.1 | 46.6 / 40.6 |
| 800 | 36.5 / 27.9 | 44.5 / 46.6 | 0.431 / 0.347 | 21.1 / 15.0 | 44.4 / 42.6 | 37.9 / 37.5 | 44.2 / 39.7 |

0.90 m/s 的目标已经换给宽速度教师。700 对两位教师的误差同时下降，但沿两位教师差异方向的投影也略小。正交分量从 22.0 降至 14.1，说明偏离两位教师连线的变化缩小了。到 800，对宽速度教师的误差反而变大。各列分别取中位数，不能用中位数直接代入逐路线分解式。

三挡的教师轨迹上，三份快照的全程、首触前、越障段误差中位数都降低。实际三挡通过数却减少。以碎块为例，两位教师都能通过 0.90 m/s，系数 8 的 700 失去这一档，强化约束后找回了这一档却丢掉 1.00 m/s。仅凭标签分工解释不了这两次翻转。

## 触地速度与高度场卡足

两位教师都能过 0.90 m/s 的碎块，系数 8 的 700 却在 4.038 s 首次检出左前足两侧对顶。该足 3.98–4.00 s 的球心从 99.6 降到 53.4 mm，4.02 s 只剩 14.8 mm。这是世界坐标高度，地面也在变化。为了区分落脚来得太快和卡住后求解器给出异常力，向前追到了触地时。

[Walk These Ways 的速度项](https://github.com/Improbable-AI/walk-these-ways/blob/0e7236bdc81ce855cbe3d70345a7899452bdeb1c/go1_gym/envs/rewards/corl_rewards.py#L134-L140)在接触时使用上一时刻的下行速度平方。[Unitree 的落足项](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/9a8e1313c762e7f21ca9543950c8323a7d24e230/src/tasks/velocity/mdp/rewards.py#L220-L238)读取新接触时的力。这里[深陷后的力对接触求解参数很敏感](heightfield-contact-response.md)，先查进入接触时的垂直速度。

在三份对照中看到现象后，[先记录比较办法](https://github.com/Mtrya/go2-stride/issues/649#issuecomment-7653669372)，再看本轮候选。只用五档直行中的连续起伏与碎块两类高度场，每份策略 10 条。以 20 ms 采样时同一足端球体同时出现两条近水平、方向相反且各至少 10 kN 的法向力为检出条件，要求法向量 z 分量绝对值不超过 0.1、内积不大于 −0.99。每条路线只取第一次检出。回放时逐步核对机身位置、四元数和控制力矩。

每 2 ms 记录足端球体与高度场间距不大于零的连续接触段，取包含首次检出那一段起点的球心速度。用积分前广义速度乘球心位置的雅可比矩阵，核对三个方向均与 MuJoCo 直接读数相符。用世界坐标下的负 z 速度作为向下速度，和同一只脚在本次路线此前各段起点的最大值比较。很短的分离后再接触也计入。见 `speed-panel/<策略>/landings.csv` 和 `speed-panel/landings.json`。

![三份对照的 12 次和新候选的 5 次首次对顶，都出现在同一只脚当时为止下落最快的接触段。蓝点为未检出且通过路线的单次峰值。](assets/motion-reference-strength/landings.png)

**在三份对照的 30 条中，12 条检出。新 700 的 10 条中，5 条检出。** 对照的 12 次和新 700 的 5 次，进入该接触段时的下行速度都超过了该脚在同一条路线此前的最大值。新 700 的五次均有同足先前记录，各有 3–5 次。进入这段接触前已离开高度场 122–190 ms，进入时向下 2.37–3.20 m/s，10–30 ms 后首次采到对顶，末秒仍为 50/50。

这个相对排序有两个局限。首先，尽早卡住的脚可供对比的记录较少，对照里最少只有一次。其次，未检出且通过的路线也会出现相近甚至更高的速度。新 700 在碎块 0.90 m/s 通过时最大为 2.63 m/s，宽速度教师有一条达到 3.06 m/s。旧 700 在碎块 1.10 m/s 以 2.80 m/s 落地后短时检出，随后仍通过。速度、几何和后续支撑没有在这里被分开控制，不能由这个排序认定原因或设定失败阈值。

**能否用训练端的控制频率观察到这项差异？** 事后对上述同一批接触段换算。以首次触地所在的 20 ms 控制周期为准，在周期开始时取球心瞬时速度，17 次中 10 次保持上述排序。改取该周期球心高度降幅除以 0.02 s，有 13 次保持。对应新 700 分别是 3/5 和 4/5。全部 17 次在周期末次物理求解时都已从上周期末的未接触转为接触。这里比较的是几何接触，Genesis 训练端还需核对按力判定的着地。

## 站姿、慢走和操作者指令

[姿态对照录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-strong-motion-posture.mp4)右下角为本轮 700。看站立、下蹲和起立各自的末秒，四足全程着地，实测高度分别为 297、206、300 mm。站立与再起立的前后小腿角差分别为 0.507、0.556 rad。相比发布版的 0.729、0.796 rad，缩小 30.5%、30.1%，达到 25% 的要求。相比旧 700 的 0.414、0.465 rad，后腿弯曲更明显。同一批教师站立和起立观测，关节目标误差也由 32.9、28.2 升至 49.6、45.5 毫弧度。单独的开发站立测试中无抬脚，水平速度 RMS 为 0.0036 m/s。

[变速停步的三视角与接触带](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-strong-motion-gait.mp4)中，0.40、0.90、1.50、2.00、2.80 m/s 五段后半程分别实测 0.386、0.855、1.463、1.985、2.797 m/s。0.90 和 1.50 m/s 的两组对角支撑合计占 72% 和 78%，2.80 m/s 有 18% 的帧四足腾空。减速后四足恢复连续接触，变速停步通过。

一挡慢走的问题仍在。静止 5 s 后以 0.35 m/s 前进 4 s，末 2 s 实速 0.336 m/s。完整摆动要求窗口内离地至少 60 ms 再落地，左右后脚分别 7、8 次，两前脚均为零。左右前脚的最大净空仅 3.35、2.94 mm，法向载荷超过 10 N 时累计接触点滑移 156、165 mm，超过 20 N 仍有 65、67 mm。录像末段可以看到前脚贴近地面移动。指令降到 0.20 m/s，从静止起步和从 1.00 m/s 降速进入，末 2 s 实速为 0.016 和 0.081 m/s。见 `entry/response.csv` 和 `entry/slip.csv`，与 [#648](https://github.com/Mtrya/go2-stride/issues/648) 一致。

固定极端指令 `(2.0, 0.5, 1.5)` 相对零指令，600、700、800 的平地横向响应分别为 +0.073、+0.233、+0.079 m/s，均超过 +0.065 m/s。极端台阶的满杆阶段均有动作响应，仍分别在 3.68、4.34、3.92 s 跌倒。此项检验操作者能否持续给出有效指令，允许跌倒。

另用 Xvfb 和 CPU 软件渲染打开 `go2-demo` 实际窗口，发送蹲起、一挡与三挡前进、组合转向、急停、复位和四挡按键。两段共 977 步，未跌倒。四挡组合 `(2.8, 0.5, 1.5)` 后半实测 `(2.473, 0.294, 1.307)`，单位依次为 m/s、m/s、rad/s。实录在 `keyboard`，逐步重放在 `live-replay`。`paired` 另用同一份 974 步输入比较四份策略。本次没有实物手柄和跨机验证。

## 结论

动作偏移减小了，真实通过也有得有失。系数 32 的 700 保住更多原通过项，通过了极端输入响应，仍付出了三挡起步不稳和高速冲坡跌倒的代价。这个种子下的结果不支持继续提高运动系数，`go2-demo` 和固定预设都保留原版本。

[后续实验 #652](https://github.com/Mtrya/go2-stride/issues/652)从三挡更稳的系数 8 对照出发，检验在训练中减缓触地时的足端下落，能否减少高度场上的持续卡足。还要同时看慢走时是否更少抬脚、滑移是否加重，避免用另一种失败换取较小的落地速度。

## 复跑

只想复核手感时，可单独下载[实验权重 go2-strong-motion-0700.pt](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-strong-motion-0700.pt)，SHA-256 为 `519d9c671318c2a4e208000b4a48fe367166e3d32b23de5db027526cd9c24463`。在仓库根目录运行 `uv run --locked go2-demo --checkpoint go2-strong-motion-0700.pt --terrain rubble --split rough-development`。它与归档的 `strong-motion/keyboard/policy.pt` 字节一致，有上述已知退化。

从 [go2-570-local-rerun](https://github.com/Mtrya/go2-stride/releases/tag/go2-570-local-rerun) 下载下表文件，均解压到 `evidence`。本次归档包含资格检查与正式训练的代码、日志、逐轮核验、权重、脚本、轨迹和录像。`report.json` 汇总开发比较，`evaluation/selection.json` 记录选权，`keyboard` 保存实际输入和选中权重。`paired-motion.csv` 对齐 27 组固定观测误差和闭环结果，`teacher-directions.json` 给出四条换教师路线的投影。补充试验会复用旧版的输入序列与对照数据。

| 文件 | 用途 | SHA-256 |
| --- | --- | --- |
| [go2-strong-motion.tar.gz](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-strong-motion.tar.gz) | 本轮系数 32 | `583beabfc03c84f5bcbffd9d01908ed68700d9c29863dec689d168482b8ed2ee` |
| [go2-crossing-reference.tar.gz](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-crossing-reference.tar.gz) | 系数 8 的对照 | `53d1e156988e1e9b5305a6f3e47e69feedd14f54d36820eb773f3774e75cb94a` |
| [go2-terrain-hardening.tar.gz](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-terrain-hardening.tar.gz) | 宽速度 800 和原开发轨迹 | `d408954279bf4ccc4163b9355d9719aab5b7b537d9b3156aba8185becbe7e504` |
| [go2-moving-reference.tar.gz](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-moving-reference.tar.gz) | 发布 0400 和键盘对照 | `3f76223161f3fc323c3cbb66e78f0b1675bdd4a40adccb013c07e2940fe98c4d` |
| [go2-short-continuation-retention.tar.gz](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-short-continuation-retention.tar.gz) | 九条运动观测 | `f1c9c6adc6f1ecebb449e5f5a670c79745639f45b03415eabbf70f9454b7035a` |

在 [95f37de](https://github.com/Mtrya/go2-stride/commit/95f37de3e3663e44dcb69d2984b6c5350619893d) 的仓库根目录，用 Colab GPU 从同一 0400 分别启动两次训练。使用训练包内的 `colab/train-hardening.sh` 可查原文件名。下列命令直接引用归档中的对应权重，核验按内容摘要匹配。

```sh
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
initial=evidence/moving-reference/keyboard/policy.pt
teacher=evidence/terrain-hardening/colab/hardening-formal/policy-0800.pt
uv sync --locked --extra genesis
for run in qualify formal; do
    set --
    if [ "$run" = qualify ]; then set -- --num-envs 416 --iterations 32; fi
    uv run --locked --extra genesis python -m go2_stride.genesis.train --device cuda --init-policy "$initial" --config configs/perceptive-terrain-hardening.toml --moving-reference-weight 32 --auxiliary-reference-policy "$teacher" --standing-reference-weight 1 --crossing-reference-min-speed-m-s 0.90 --output "$run" "$@"
    uv run --locked --extra genesis python evidence/strong-motion/colab/verify-training.py "$run" "$initial" "$teacher"
done
```

本机 Linux CPU 可直接用归档的候选复跑。准备 FFmpeg、ffprobe、fontconfig、Noto Sans CJK SC、DejaVu Sans、支持 EGL 的 Mesa 和项目固定的 Go2 模型。脚本会新建 `replay`，执行选权、开发复核、键盘回放、同观测动作对照、接触检查和视频重建。末尾检查记录和逐步轨迹是否与归档一致，跨软件版本或硬件的浮点差异可能让逐字节比较失败。

```sh
set -eu
uv sync --locked
uv pip install pillow==13.0.0
bash evidence/strong-motion/scripts/reproduce.sh evidence replay
```

安装 `rsvg-convert` 后，可用 `python evidence/strong-motion/scripts/motion_figure.py replay/paired-motion.csv paired-motion.png` 重画逐路线对照，用 `python evidence/strong-motion/scripts/landing_figure.py replay/speed-panel landings.png` 重画落地速度图。

本机从新解压的归档选出的仍为 700。复跑脚本比对 45 项记录和 860 份分组轨迹 CSV，全部一致。另按相对路径和键盘回放文件名核对，归档中的 866 份 CSV、5 段录像与两张数据图在上述环境下都能逐字节重建。
