# 减缓落地能减少高度场卡足吗？

**这次加的代价没有让脚落得更慢，也没减少卡足。** 两份入选策略都能在起步前等 0.60 s、再以 1.00 m/s 前进时通过四种地形。在碎块上改为立即起步或等待 2、3 s，三次都没有走完。它多保住两项发布能力，却在高速右转切到后退时侧翻。保留发布 0400，落地代价默认关闭。

[三挡与相邻速度同步录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-landing-descent-cruise.mp4) · [高速转后退](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-landing-descent-reversal.mp4) · [站姿与慢走近景](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-landing-descent-posture.mp4) · [变速和停步](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-landing-descent-gait.mp4) · [实验权重](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-landing-descent-0700.pt) · [完整记录](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-landing-descent.tar.gz)

## 问题与判据

[上轮的落地分析](motion-reference-strength.md#触地速度与高度场卡足)中，40 条高度场直行有 17 条检出同一只脚同时受到方向相反的巨大法向力。每一次首次出现这种接触，对应落足的下行速度都超过了这只脚在该路线此前的最大值。走完的路线也有很快的落足。这个关联是否能用来改进策略，取决于训练能否真的减慢落地，以及减慢后能否减少持续卡足。

[#652](https://github.com/Mtrya/go2-stride/issues/652) 以[按速度切换教师的 #647](crossing-action-reference.md)为对照。两组都用同一组运动和站立教师。每组只比较第 600、700、800 次更新，按[原顺序](https://github.com/Mtrya/go2-stride/issues/617#issuecomment-7648827579)依次取保留项多、三挡四地形通过多、开发分高、两种站姿中较差的相对角差小、更新较晚的权重。保留集由发布版通过的 20 个常规开发项和下楼、变速停步两项补充组成。起步等待、五档速度和落地分析都在选定权重后进行。

- **能否继续采用。** 保留至少 19/22。三挡等待 0.60 s 要 4/4，四种等待合计至少 14/16，五档直行至少 17/20。站立和再起立最后一秒都要四足全程接触，前后小腿角差分别比发布版缩小至少 25%。常规开发项无新增跌倒，持续极端输入响应通过。
- **何时看预留。** 保留 22/22 且三挡 4/4，或者满足[团队建议的独立复核条件](https://github.com/Mtrya/go2-stride/issues/617#issuecomment-7653160338)，即保留至少 20/22 且前述其余条件全部满足。只评选定者。发布仍需两套原通过项、步态及跨机复核。
- **如何判断落地变化。** 在连续起伏、碎块各五条直行中，按地形和指令逐条配对。只对共同通过的路线比较速度分布，避免停在原地的策略因少走一段而显得落地更慢。对顶和末秒仍卡住的路线数则统计全部十条。另查通过用时、落地次数、一挡摆动和带载滑移。

## 训练端测到了什么

[Walk These Ways](https://github.com/Improbable-AI/walk-these-ways/blob/0e7236bdc81ce855cbe3d70345a7899452bdeb1c/go1_gym/envs/rewards/corl_rewards.py#L134-L140)用前一时刻的足端下行速度平方。[Unitree 的落足项](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/9a8e1313c762e7f21ca9543950c8323a7d24e230/src/tasks/velocity/mdp/rewards.py#L220-L238)在新接触时才计入。这里沿用 Genesis 训练环境的接触定义，足部竖直合力超过 1 N 且此前离地，才算一次着地。上轮用 20 ms 周期平均速度还保留 13/17 次同足最快的排序，用周期起点速度只剩 10/17，故选周期平均。

在一次控制前后读取足端碰撞球心的世界高度，令 $v=(z_{前}-z_{后})/0.02$，单位为 m/s。每只新着地的脚扣 $0.04\max(v-1,0)^2$，四足相加。差分在复位前结束。原对照十条高度场路线共 421 次按 50 Hz 识别的落地，下行速度的四分位数为 1.13、1.36、1.63 m/s。留出 1 m/s 以内不扣分，1.4 m/s 扣 0.0064，2.5 m/s 扣 0.09。训练不读取验收标签。

### 真实下落和训练批次

Colab T4 做了开启、关闭两次同种子下落。6 个环境各走 24 步，其中一个在空中复位。每步的位姿相同。碰撞球心与按小腿位姿和球心偏移独立计算的位置，最大坐标差小于 7.46×10⁻⁸ m。16 次新触地中 4 次扣分，共 0.07069。逐步奖励差与独立计算的最大误差小于 5.22×10⁻⁸。见 `colab/drop-check.json` 和 `drop-*.npz`。

**周期平均会漏掉较快的落地。** 抬高 0.18 m 后下落的四脚均被扣分。抬高 0.24 m 时，同一周期包括接触后的减速，读数只有 0.77–0.79 m/s，四脚都没被扣分。因此 MuJoCo 另在 2 ms 求解步上检查接触开始时刻。

用[训练源码 afa4ca5](https://github.com/Mtrya/go2-stride/commit/afa4ca5622fdd262ca519a1d15b6d36a34df3595)对照 #647。训练包内的 77 份输入只有 `genesis/env.py` 和 `genesis/train.py` 两份源文件变化。`colab/landing.toml` 在[原配置](../../configs/perceptive-terrain-hardening.toml)的 `[environment]` 下增加 `foot_landing_speed_weight = 0.04`。两组从同一发布 0400 起步，Actor 输入统计冻结，种子 1，运动系数 8，站立系数 1，非平地直行从 0.90 m/s 起改用宽速度 800 教师。各地形仍有八档速度，PD 两项增益各自独立变化 ±10%。

| Colab T4 运行 | 环境 × 步数 × 更新 | 着地次数 | 扣分次数 | 总扣分 | 首批平均奖励降幅 / 首批每步代价 |
| --- | --- | ---: | ---: | ---: | ---: |
| 资格检查 | 416 × 24 × 32 | 105,832 | 27,365 | 363.564 | 0.000644684 / 0.000644657 |
| 正式训练 | 1,024 × 24 × 800 | 6,057,345 | 1,742,030 | 26,940.057 | 0.000679970 / 0.000679849 |

首批与 #647 的地形记录、指令计数、跟踪误差、跌倒数和教师样本数一致。正式训练从原始权重重新开始，用时 2,245.5 秒，共 19,660,800 步。16,336,770 步有运动目标，其中 2,548,789 步用宽速度教师。3,324,030 步停步，其中 1,647,420 步有站立目标。28.8% 的着地受到扣分，摊到每个环境步平均扣 0.00137。见 `training-pair.json` 及 `colab/hardening-formal/verification.json`。

[第一台实例](https://github.com/Mtrya/go2-stride/issues/652#issuecomment-7655048851)在正式训练期间失联，未取回可评估的正式权重。上表使用[同配置完整重跑](https://github.com/Mtrya/go2-stride/issues/652#issuecomment-7655613290)。两次资格检查首批相同，但前一台 32 次更新后是 106,432 次着地、总扣分 351.661。相同种子仍有波动。每组只得到一条完整训练轨迹，无法分离奖励改动和训练波动各自造成的影响。

## 哪些能力变了

| 策略 | 保留 / 22 | 开发 / 21 | 三挡 / 4 | 极端输入响应 | 相对发布版丢失的通过项 |
| --- | ---: | ---: | ---: | --- | --- |
| 发布 0400 | 22 | 20 | 2 | 未通过 | 无 |
| 对照 700 | 18 | 17 | 4 | 未通过 | 前推、碎块、下楼、四地形直行 |
| 加代价 600 | 19 | 18 | 3 | 通过 | 高速急转、碎块、下楼 |
| **加代价 700** | **20** | **18** | **4** | **通过** | 高速急转、台阶 |
| 加代价 800 | 18 | 16 | 2 | 通过 | 前推、碎块、台阶、四地形直行 |

开发四地形直行是 0.90 m/s 的一项组合测试，三挡是 1.00 m/s 的四条独立测试。对照与新 700 都没通过开发障碍的地形停步。新 700 在台阶左斜行时前向速度均方根误差为 0.156 m/s，略超 0.15 m/s。高速急转则有新增跌倒。选权、触发条件逐项结果和原始失败原因分别见 `evaluation/selection.json`、`evaluation/comparison.json` 与 `evaluation/0700/dev/summary.json`。

### 高速急转结束后发生了什么

[跌倒录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-landing-descent-reversal.mp4)的前 6.60 秒包含站立、冲刺、左转、右转。在 6.60 s 右转结束时，指令由前进 2.00 m/s、偏航 −1.50 rad/s 切换到后退 1.00 m/s。对照的横滚角从 1.7° 变为 7.42 s 时的 0.5°，已退至 −0.86 m/s。新 700 在切换时横滚 1.4°，7.00 s 为 −15.4°，7.20 s 为 −25.6°，7.42 s 为 −62.4°，此时侧向速度已达 1.42 m/s。可从 `report.json` 的 `reversal` 和对应的 `high-speed-whip/body.csv`、`velocity.csv` 复核。这里能确定的是失稳发生在反向制动期间，不能仅凭两次不同的闭环运动认定原因。

极端输入另计。在台阶上持续推满，新 700 仍在 3.96 s 跌倒。通过指的是它响应了操作者。满杆和零杆分支头十步的力矩差均方根为 11.06 N·m，平地配对的前向、侧向和偏航平均速度差为 +1.251 m/s、+0.155 m/s、+1.298 rad/s。

### 三挡与相邻速度

| 入选策略 | 等待 0 s | 0.60 s | 2 s | 3 s | 三挡合计 | 五档直行 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 对照 700 | 4/4 | 4/4 | 3/4 | 4/4 | 15/16 | 18/20 |
| 加代价 700 | 3/4 | 4/4 | 3/4 | 2/4 | 12/16 | 16/20 |

三挡的四种等待中，新 700 的台阶和离散障碍全过，连续起伏只在等待 3 s 时失败，碎块只在等待 0.60 s 时成功。四条失败路线的最后一秒，50 个控制步都检出同足对顶。两策略从等待 0.60 s 开始再换指令速度，得到下表。1.00 m/s 这一列的机身、速度和足端轨迹均逐字节匹配上表对应试次。

| 入选策略 | 0.75 m/s | 0.90 m/s | 1.00 m/s | 1.10 m/s | 1.20 m/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 对照 700 | 4/4 | 3/4 | 4/4 | 4/4 | 3/4 |
| 加代价 700 | 4/4 | 4/4 | 4/4 | 2/4 | 2/4 |

新 700 找回了 0.90 m/s 碎块，失去了 1.10 m/s 的两条高度场路线和 1.20 m/s 离散障碍。后者在 2.68 s、机身 x = 2.192 m 时提前出界。两版均未通过 1.20 m/s 碎块。五档结果见 `speed-panel/{prior,student}/summary.csv`。新 700 的起步等待、五档和新增跌倒均未达到独立复核条件，未打开预留。

## 把落脚、接触和前进对齐

在地形主体内，以足端球心所在的世界坐标 $0.65 < x < 3.05$ m 为准。分别使用两种下行速度，向上取零。50 Hz 轨迹在同一足由未接触变为接触时，用相邻球心高度差除以 0.02 s。2 ms 求解逐步查足球与高度场的接触，在一段接触刚开始时读取积分前的球心速度，并用几何雅可比乘广义速度核对。两种定义会检出不同的落地次数。MuJoCo 在这里用几何接触，训练用竖直力阈值。

![左图显示六条共同通过路线的落地速度变化，右图显示 1.10 m/s 碎块右前脚的脱困和滞留。](assets/foot-landing/paired-descent.png)

| 共同通过的地形、速度 | 50 Hz 落地次数 | 50 Hz 下行速度 P90（m/s） | 2 ms 落地次数 | 2 ms 下行速度 P90（m/s） |
| --- | ---: | ---: | ---: | ---: |
| 起伏 0.75 | 52 → 51 | 1.692 → 1.750 | 54 → 52 | 2.006 → 1.832 |
| 起伏 0.90 | 43 → 43 | 1.694 → 1.761 | 43 → 43 | 1.990 → 1.924 |
| 起伏 1.00 | 38 → 39 | 1.895 → 1.759 | 38 → 39 | 1.970 → 2.004 |
| 起伏 1.20 | 33 → 31 | 1.892 → 2.010 | 34 → 31 | 2.232 → 2.294 |
| 碎块 0.75 | 48 → 50 | 1.864 → 2.175 | 48 → 50 | 2.118 → 2.351 |
| 碎块 1.00 | 37 → 35 | 1.940 → 1.988 | 37 → 36 | 2.398 → 2.403 |

箭头从原对照指向新 700。P90 为每条路线单独取的第 90 百分位。先求同路线变化，再取六条的中位数，50 Hz 增加 0.063 m/s，2 ms 增加 0.020 m/s。起伏前三档的变化方向在两种采样下甚至相反。两种落地次数的配对变化中位数都是 −0.5 次。以机身首次通过 x = 0.65 m 和 3.05 m 之间的时间计算，用时变化中位数为 +0.007 s。逐路线见 `speed-panel/paired-landings.json`，两套逐足数据在 `sampled-landings.csv` 和 `landings.csv`。

### 同一只脚，一次脱困，一次停住

沿用 [#639](https://github.com/Mtrya/go2-stride/issues/639) 的对顶诊断。每个控制周期只查最后一个求解步，同一只脚与地形的两个接触各有至少 10 kN 法向力，单位法向的竖直分量绝对值均不超过 0.1，彼此点积不大于 −0.99。它描述仿真接触解，不能把两个很大的反向力当成同等量级的净受力。

十条高度场路线中，两版各有三条至少检出一次对顶，末秒 50/50 步都检出的由两条增到三条。新 700 的三次首次对顶分别出现在起伏 1.10 m/s 的左后脚、碎块 1.10 和 1.20 m/s 的右前脚。按 2 ms 触地速度看，这三次又都是该脚截至当时下行最快的一次。用触地所在周期的平均速度比较，只剩最后一次符合。另有一次未检出对顶且走完的碎块 0.75 m/s 路线，最快落地达 2.99 m/s，单看速度不足以判定会卡住。

[同步录像第三段](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-landing-descent-cruise.mp4)从视频 19.20 s 开始，画面右上角为试次时间。下排是 1.10 m/s 碎块，半速播放两版右前足受阻前后的动作。

| 同一条路线 | 右前足触地时刻 | 周期平均 / 初触下行速度（m/s） | 首次对顶时刻 | 此时球心低于当地地表 | 检出步数 | 机身最终 x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 对照 700 | 2.676 s | 2.384 / 2.805 | 2.698 s | 4.13 mm | 28 | 7.56 m |
| 加代价 700 | 2.746 s | 2.162 / 3.004 | 2.798 s | 9.61 mm | 291 | 2.16 m |

按周期平均看，新策略落脚更慢。按初触瞬间看，它反而更快。对照的右前足随后离地，机身越过 3.20 m 终点。新 700 的右前足留在 x ≈ 2.33 m，机身末秒仅后移 0.39 mm。这条失败轨迹单列分析，不混入六条共同通过的速度表。见 `speed-panel/landings.json`、`{prior,student}/contact-audit.json` 和两份 `rubble-1.10/feet.csv`。

## 站姿和一挡慢走

[站姿录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-landing-descent-posture.mp4)的下排两份 700 都比左上角的发布版前后腿更对称，但后腿仍有弯曲。新 700 站立、蹲下、再起立的末秒均全程四足接触，平均高度 0.298、0.205、0.301 m。站立与再起立的前后小腿角差为 0.414、0.464 rad，较发布版缩小 43.3%、41.7%，与原对照的 0.414、0.465 rad 接近。

[一挡复核](https://github.com/Mtrya/go2-stride/issues/648)用平地先站 5 s，再前推 0.35 m/s 共 4 s，统计最后 2 s。新 700 实速 0.348 m/s，左、右前脚最大净空只有 4.33、3.98 mm。法向力超过 10 N 时接触点累计滑移分别为 155、151 mm，对照为 152、156 mm。改用 20 N，新策略仍有 67、63 mm。0.20 m/s 小杆量从静止起步实速仅 0.012 m/s，从三挡降速进入则有 0.154 m/s。

50 Hz 下以连续三帧未接触再着地计算，新策略双后脚各 8 次，左前 1 次、右前 0 次。左前的三个采样点是 7.40、7.42、7.44 s，几何净空 0.34、4.19、0.21 mm。足球接触余量为 1 mm。2 ms 求解记录在首尾两点仍有正法向力，全窗左右前脚最长连续卸载分别只有 38、36 ms。不能把那一次计数当成已持续卸载 60 ms。前足拖滑仍然明显。数据在 `entry/{response,slip}.csv` 和 `entry/student/0.00-to-0.35/{feet.csv,solved.npz,swings.json}`。

[三视角变速录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-landing-descent-gait.mp4)可见中速对角交替，高速出现腾空，停下后接触条连续。按各段后半段统计，1.50 m/s 指令的实速 1.458 m/s，两组对角支撑占 40% 和 42%。2.80 m/s 指令的实速 2.796 m/s，腾空占 16%。另从隔离窗口给实际键盘输入，记录蹲起、一挡、三挡、三轴组合、停步、复位和四挡，680 加 288 步都没有跌倒。`keyboard/trace.jsonl` 可经演示入口重放，这一段只验输入与回放，不替代高速反向测试。

## 结论

保留原发布权重。0.04 的落地代价在训练中确实生效，但入选权重既没有稳定减缓落地，也没有降低对顶或持续卡滞的路线数。两次采样在关键失败上甚至给出相反排序，直接放大这个系数的依据不足。该结果只覆盖当前代价、训练预算和一组入选权重，仍不能排除更接近初触速度的训练信号有用。[#617](https://github.com/Mtrya/go2-stride/issues/617) 的主要缺口依然是同时保住常规控制、不同起步和相邻速度的通过性。

## 复跑

[单独下载 700](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-landing-descent-0700.pt) 的 SHA-256 为 `45bffacab3bfdf6b024302b360d4e1674a4408f026b0e2a52c91c11318f6906d`。可用 `uv run --locked go2-demo --checkpoint go2-landing-descent-0700.pt --terrain rubble --split rough-development` 在开发碎块上试驾。若要精确对照等待和速度，使用下方固定回放。

将下列五个归档分别解压到同一 `evidence` 目录，各自保留顶层目录。`landing-descent` 是本轮，`crossing-reference` 是对照，另三份提供发布版、宽速度教师、键盘和固定观测。`colab` 内含来源版本、实际运行配置、完整日志与权重，`evaluation` 内含三个开发候选与入选者的扩展验收。`paired-motion.csv` 在九条固定观测路线、三次更新上另列同状态关节目标误差，不能代替闭环判分。

| 文件 | SHA-256 |
| --- | --- |
| [go2-landing-descent.tar.gz](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-landing-descent.tar.gz) | `910ebcd50b0241c76af2a27e75b425a6a1f9027a172e7f3c0580c3ae6e8ee0f6` |
| [go2-crossing-reference.tar.gz](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-crossing-reference.tar.gz) | `53d1e156988e1e9b5305a6f3e47e69feedd14f54d36820eb773f3774e75cb94a` |
| [go2-terrain-hardening.tar.gz](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-terrain-hardening.tar.gz) | `d408954279bf4ccc4163b9355d9719aab5b7b537d9b3156aba8185becbe7e504` |
| [go2-moving-reference.tar.gz](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-moving-reference.tar.gz) | `3f76223161f3fc323c3cbb66e78f0b1675bdd4a40adccb013c07e2940fe98c4d` |
| [go2-short-continuation-retention.tar.gz](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-short-continuation-retention.tar.gz) | `f1c9c6adc6f1ecebb449e5f5a670c79745639f45b03415eabbf70f9454b7035a` |

以下命令在[源码 afa4ca5](https://github.com/Mtrya/go2-stride/commit/afa4ca5622fdd262ca519a1d15b6d36a34df3595)的仓库根目录执行。复核结果可以直接使用归档权重。Linux CPU 使用 Python 3.13.11、PyTorch 2.15.0、MuJoCo 4.1.0、NumPy 2.5.5 和 Pillow 13.0.0。需 FFmpeg、ffprobe、fontconfig、Noto Sans CJK SC、DejaVu Sans、支持 EGL 的 Mesa 与项目固定的 Go2 模型。画图另需 `rsvg-convert`。

```sh
set -eu
uv sync --locked
uv pip install pillow==13.0.0
bash evidence/landing-descent/scripts/reproduce.sh evidence replay
uv run --no-sync python evidence/landing-descent/scripts/descent_figure.py replay/speed-panel paired-descent.png
```

脚本在新目录 `replay` 内重新选权，逐项核对原始轨迹、统计和视频。逐字节比较适用于相同软硬件环境。本机用新解压的归档重新选出 700，脚本核对 50 项记录与 862 份分组 CSV。补查键盘回放等输出后，全套 868 份 CSV、5 段录像和上图均逐字节一致，62 份 MuJoCo 与固定观测 NPZ 中的数组也逐项相等。换平台出现分歧时先核对权重、场景摘要和首个不同的控制步。

另从 Release 下载实验权重，使用上方演示命令追加 `--smoke-steps 150`，平地、坡面、台阶、障碍、连续起伏和碎块均完成 150 个数值有限的控制步。这里仅检查演示入口。

需要重新训练时，在 Colab T4 使用 Python 3.13.18、PyTorch 2.15.0+cu132、Genesis World 1.5.0。下列命令在新目录保存下落配对结果和两组训练。资格检查和正式训练各自从原 0400 载入，不能从资格权重继续。实际执行脚本见 `colab/{setup,train,collect}-hardening.sh`。

```sh
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
uv sync --locked --extra genesis
record=evidence/landing-descent/colab
mkdir training
cp "$record/landing-drop.py" training/
cp evidence/moving-reference/keyboard/policy.pt training/candidate-0400.pt
cp evidence/terrain-hardening/colab/hardening-formal/policy-0800.pt training/standing-0800.pt
for arm in control landing; do
    uv run --locked --extra genesis python training/landing-drop.py "$arm"
done
for run in qualify formal; do
    set --
    if [ "$run" = qualify ]; then set -- --num-envs 416 --iterations 32; fi
    uv run --locked --extra genesis python -m go2_stride.genesis.train --device cuda --config "$record/landing.toml" --init-policy training/candidate-0400.pt --moving-reference-weight 8 --crossing-reference-min-speed-m-s 0.90 --auxiliary-reference-policy training/standing-0800.pt --standing-reference-weight 1 --output "training/$run" "$@"
    uv run --locked --extra genesis python "$record/verify-training.py" "training/$run" training/candidate-0400.pt training/standing-0800.pt
done
```
