# 平地站稳后加入第二份动作参考，能否保住原来的运动能力？

**继续使用发布 0400。** 加入站姿参考后，入选的 800 把站立与再起立的前后小腿角差各缩小约 45%，原通过项保留 19/22，与上一轮持平。三挡换起步时间后只过 11/16，低于事先要求的 12/16。台阶的三次三挡失败均出现前脚陷入等高拼接处的现象。只合并碰撞面的诊断副本能恢复通过，正式得分仍按原场景。

[四策略站姿与低速回放](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-standing-reference-posture.mp4) · [800 三视角变速](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-standing-reference-gait.mp4) · [台阶接缝与同状态受力](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-standing-reference-stairs.mp4) · [完整证据](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-standing-reference.tar.gz)

## 问题与判据

[只拓宽地形速度、加入 PD 随机化和名义站姿代价](perceptive-terrain-hardening.md)的第 800 次快照，站立和再起立的前后小腿角差缩小约 64%，却只保住发布 0400 原先通过的 22 项中的 16 项。[加上运动参考](moving-action-retention.md)的第 700 次快照保住了 19 项，站姿角差只减小约 21%。[#643](https://github.com/Mtrya/go2-stride/issues/643) 检验能否用这两次训练的互补信息改善同一个策略。运动参考仍为发布 0400，新增的站姿参考为第一轮的 800。下文分别简称“发布版”“站姿教师”，上轮仅加运动参考的结果简称“运动版”。

沿用 [#617 的选择顺序](https://github.com/Mtrya/go2-stride/issues/617#issuecomment-7648827579)。只在开发数据比较 600、700 和 800。先看原通过项保留数（开发 20 项加下台阶和变速停步），再看等待 0.60 s 后三挡 1.00 m/s 的四地形通过数、开发总通过数、站立与再起立中保留角差比例的较大值（越小越好），最后取较晚者。只有保住 22/22 且三挡 4/4 才复核预留集。只对入选者补测等待 0、2、3 s。原物理模型和通过判据不变。

本轮收益要求保留至少 19/22，三挡至少 3/4，四种等待合计至少 12/16，站立和再起立末秒均四足全程接触且前后小腿角差各降低至少 25%。角差取同一对腿左右小腿关节角末秒均值后，求前后两组之差的绝对值。单列各腿角度、身高与俯仰，判断对称性从何而来。这是本次开发比较的判据，发布还受 [#617](https://github.com/Mtrya/go2-stride/issues/617) 的跨设备、预留和演示要求约束。

## 两份训练参考

[多教师四足控制论文](https://arxiv.org/pdf/2610.10601)的式 (2) 和在线采样方法影响了两个选择。在学生访问到的状态上重新求教师动作，每帧至多采用一个与任务对应的标签。这里直接续训发布版，拟合 12 维有界动作均值，省去教师方差、分阶段调度和任务采样器。运行时只加载学生的一份权重。

- 每个非零指令步保留原运动损失，系数 8。
- 只在平地连续零指令至少 0.24 s、目标是名义 0.315 m、该步结束后身高在目标 ±0.03 m 时，加入站姿教师的动作损失，系数 1。沿用名义姿态代价的实际触发位，再筛平地。第一步制动、低姿目标和地形穿越均不使用站姿标签。
- 两位教师都看动作执行前的学生观测。每个小批次内对各自选中的原始帧分别取动作均方误差均值，空集贡献为零。站姿权重的量级取自上轮名义姿态触发步约为运动步的八分之一。左右镜像样本只参加 PPO。两份参考均冻结，学生的 Actor 输入统计也冻结。

[代码 d5370fc](https://github.com/Mtrya/go2-stride/commit/d5370fc69b735c9839bf54a683eaf61fe98ff220) 和 [训练配置](../../configs/perceptive-terrain-hardening.toml)使用种子 1、0.35–1.20 m/s 的八档越障速度、四份碎块和三份障碍布局、Kp 与 Kd 独立 ±10% 随机化。Colab Tesla T4 运行 Genesis World 1.5.0、Python 3.13.18、PyTorch 2.15.0+cu132。本机 Linux CPU 使用 Python 3.13.11、同版 PyTorch、MuJoCo 4.1.0，两个 Torch 线程，控制周期 20 ms，物理步长 2 ms。

416 环境 × 24 步 × 32 次资格检查耗时 57.65 s。正式从原权重重新开始，1,024 环境 × 24 步 × 800 次，共 19,660,800 个环境步，耗时 2,206.47 s。与运动版逐字段比对，两次运行都只增加了站姿教师的文件名、摘要和系数。首轮指令计数、跟踪误差、回报、地形统计、跌倒数、名义姿态触发数和累计步数均与对照相同。之后两组各自闭环采样。

正式运行有 16,370,605 个运动标签。3,290,195 个零指令步中，1,998,456 步触发名义姿态代价，筛出平地 1,644,651 步加入站姿标签。读回 Kp 36.002–43.995，Kd 0.9000–1.0997。三份候选的控制约定和 Actor 输入统计均与发布版逐项一致。四种地形八档直行速度的每档至少有 138,962 步。最高难度碎块在 Genesis 有 5,908 次通过和 47 次失败，仍需单独看 MuJoCo 结果。

## 站姿变化来自哪几条腿

用站姿教师的 450 帧实测观测去查询各个权重。站立、蹲下、起立各 3 s，目标依次为 315、200、315 mm。每段末 50 帧汇总十二关节目标相对站姿教师的均方根差。再用发布版九条运动轨迹的 3,900 帧非零指令观测，计算各路线关节目标相对发布版的均方根差，取中位数。表中每格按“运动版 / 双参考”列出同一更新时点，单位为毫弧度。

| 更新次数 | 站立 | 蹲下 | 再起立 | 运动 |
| ---: | ---: | ---: | ---: | ---: |
| 600 | 47.9 / 33.4 | 38.4 / 29.4 | 47.4 / 28.9 | 17.6 / 17.3 |
| 700 | 54.9 / 30.2 | 39.7 / 36.0 | 52.9 / 26.3 | 17.6 / 18.2 |
| 800 | 56.2 / 28.6 | 37.7 / 32.0 | 55.9 / 25.0 | 17.1 / 18.9 |

双参考在三个时点的站立和再起立动作都更接近站姿教师。下表让各策略独立闭环运行同一日程，均取末秒均值。每段四足同时着地的比例均为 100%。

| 策略 | 站立前 / 后小腿（rad） | 站立俯仰 | 站 / 蹲 / 起高度（mm） | 再起立前 / 后小腿（rad） |
| --- | ---: | ---: | ---: | ---: |
| 发布版 | −1.254 / −1.983 | −16.28° | 301 / 206 / 304 | −1.212 / −2.008 |
| 站姿教师 | −1.530 / −1.789 | −5.66° | 299 / 205 / 300 | −1.517 / −1.806 |
| 运动版 700 | −1.350 / −1.923 | −12.77° | 300 / 206 / 303 | −1.311 / −1.944 |
| 双参考 800 | −1.480 / −1.873 | −8.83° | 295 / 204 / 297 | −1.456 / −1.890 |

相对发布版，双参考 800 站立时前腿多弯 0.226 rad，后腿伸展 0.110 rad。前后角差减少的约三分之二来自前腿，身高也低了约 6 mm。录像上躯干更平，后腿仍有弯曲。再起立时同样以前腿弯曲为主。

![第三秒末的四份策略，右下为本轮 800](assets/standing-action-reference/stand.png)

## 开发验收与三挡起步

| 策略 | 开发 / 21 | 保留 / 22 | 三挡 / 4 | 四种等待 / 16 | 站 / 起角差（rad） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 发布版 | 20 | 22 | 2 | 8 | 0.729 / 0.796 |
| 站姿教师 | 15 | 16 | 4 | 13 | 0.259 / 0.289 |
| 运动版 700 | 18 | 19 | 3 | 12 | 0.573 / 0.633 |
| 双参考 600 | 15 | 16 | 3 | — | 0.403 / 0.439 |
| 双参考 700 | 16 | 17 | 3 | — | 0.415 / 0.462 |
| **双参考 800** | **17** | **19** | **3** | **11** | **0.393 / 0.434** |

600 丢低摩擦、前推恢复、碎块变指令、常规台阶、补充下台阶和直行组。700 恢复低摩擦。两次三挡均卡在碎块。800 又恢复前推、直行组和补充下台阶，失去高速冲坡。三份都通过变速停步。800 权重 SHA-256 为 `03120ddfbd5708009c4bf3dc8c3a6290e58faa1780acdcb7cdadfa7a1f7522b1`，未达到预留复核条件。

800 的四项开发失败中，台阶停步窗四足接触 100%，但左斜行时纵向速度 RMSE 为 0.156 m/s，超过 0.15。离散障碍行程中的停步窗四足同时接触为零，有 8 次抬脚。碎块变指令没到终点。高速冲坡在 2.62 s 摔倒。下台阶的纵向速度 RMSE 为 0.083 m/s。极端输入另列，600、800 通过操作者意图测试，700 对照零输入的平地横向速度差为 −0.008 m/s，未达到 +0.065 m/s。三份在极端地形指令中都摔倒了。

| 三挡起步前等待（s） | 上下台阶 | 障碍 | 连续起伏 | 碎块 |
| ---: | --- | --- | --- | --- |
| 0 | 卡住 | 通过 | 通过 | 通过 |
| 0.60 | 卡住 | 通过 | 通过 | 通过 |
| 2 | 通过 | 通过 | 通过 | 卡住 |
| 3 | 卡住 | 通过 | 通过 | 卡住 |

800 的 15 条高度场回放共复核 7,735 个控制步。碎块变指令与三挡等待 2 和 3 s 的三条失败，末秒均有[同足相反法向](heightfield-contact-response.md)。其余十二条通过路线没有检出。下面的台阶使用盒体，需要另看接触。

## 等高接缝会卡住前脚

[选好权重后](https://github.com/Mtrya/go2-stride/issues/643#issuecomment-7651543671)，三次三挡台阶失败都在机身 x≈1.40 m 处停住。前脚球心却一直停在 x≈1.61 m，恰好是第四级踏面与等高平台的交界。查阅 [MuJoCo 4.1.0 的球与盒碰撞实现](https://github.com/google-deepmind/mujoco/blob/4.1.0/src/engine/engine_collision_box.c#L46-L91)，球心进入盒内后，最近面会影响法向选择。两个相邻盒可能在本应平坦的地方都给出水平法向。因此我做了两种对照。

**同一起步完整复跑。** 在原始场景与副本上分别复跑上表四份入选权重的四种三挡起步。副本中把平台碰撞盒向前沿延伸至 x=1.37 m，原末级盒仅保留无碰撞、不可见的清障位置标记。上表面高度 0.48 m，平台远边 3.61 m，清障基准 1.61 m 和路线终点 4.68 m 均不变。沿台面三个横向位置共核对 6,003 个高度探针。原始场景的全部 48 份机身、足端与速度 CSV 与归档逐字节相同。

| 三挡上台阶 | 原场景通过 | 等高面连通后通过 | 原场景出现相反法向的等待时间（s） |
| --- | ---: | ---: | --- |
| 发布版 | 2/4 | 4/4 | 0、3 |
| 站姿教师 | 4/4 | 4/4 | 无 |
| 运动版 700 | 4/4 | 4/4 | 无 |
| 双参考 800 | 1/4 | 4/4 | 0、0.60、3 |

这里统计每个 2 ms 步同一足在这两个盒上都承受正法向力、两个指向脚的单位法向点积 ≤−0.99 且各自竖直分量绝对值 ≤0.1 的事件。五条原失败都出现过，另十一条未出现。双参考 800 的三条失败分别有 3,241、3,224、3,220 个这样的物理步，末秒的 500 步全部命中。发布版等 3 s 的那次在结束前脱困，时间已不足以走完全程。

**固定原状态只推进一步。** 完整回放中，改动拼接后的位置差可以早于首次相反法向。为分开轨迹变化和局部接触响应，在五条失败中分别取首次和末次相反法向，恢复原场景的完整积分状态，施加相同电机扭矩，各自推进 2 ms。十个原状态都逐值重现原步关节与机身位置、两处法向力。副本十次均只有一股向上支撑力。

下图取双参考 800 等 0.60 s 的最后一次。右前足球心在台面下 11.5 mm，两个盒各给出约 325 kN、方向相反的水平力。它们大致抵消，不能当作机身承受的净力，更不能外推为实物受力。副本在相同状态下给出 101.5 N 向上的法向力。第一次出现相反法向时，两边只有 99.8 和 131.3 N，这也解释了为什么只看大力阈值会错过起点。

![同一右前足、相同状态和控制量在两种碰撞表示下的求解结果](assets/standing-action-reference/foot-seam.png)

这个对照支持等高拼接会把部分落脚放大为持续卡足。它没有解释最初的下陷，也不能解释常规台阶的斜行跟踪、碎块高度场或冲坡摔倒。诊断副本的 16/16 不计入选权重、正式得分或发布判断。

## 慢走时，实际抬脚了吗？

双参考 800 的三视角变速回放连续 600 帧，低、中、高速和归零的接触时序见页首录像。各段取后半程。0.40 m/s 时前足离地很短，0.90 m/s 后对角交替更清楚。2.80 m/s 可见四足腾空，归零后四足稳定着地。

| 指令（m/s） | 实测均速（m/s） | 两组对角支撑占比 | 腾空占比 | 摆动最大净空（mm） |
| ---: | ---: | ---: | ---: | ---: |
| 0.40 | 0.388 | 20% / 20% | 0 | 11.2 |
| 0.90 | 0.847 | 32% / 36% | 0 | 28.5 |
| 1.50 | 1.451 | 46% / 36% | 0 | 41.5 |
| 2.00 | 1.966 | 44% / 42% | 0 | 42.0 |
| 2.80 | 2.758 | 34% / 34% | 16% | 45.5 |

[补充遥控检查](https://github.com/Mtrya/go2-stride/issues/643#issuecomment-7650889594)从站稳 3 s 开始，默认三挡单轴给 0.28 原始杆量 2 s，再归零 3 s。使用实际 `gamepad_command` 映射，与保持零指令的同策略配对。下表为双参考 800 的有向速度差，前后为 ±0.20 m/s，左右为 ±0.10 m/s，转向为 ±0.30 rad/s。四种策略全部 28 条含零输入的轨迹均未摔倒，归零末秒四足全程接触，水平残速 RMS 最大 0.0054 m/s，转速 RMS 最大 0.015 rad/s。

| 统计窗 | 前 | 后 | 左 | 右 | 左转 | 右转 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 前 0.5 s | 0.112 | 0.107 | 0.026 | 0.027 | 0.254 | 0.257 |
| 末 1 s | 0.017 | 0.058 | 0.007 | 0.007 | 0.293 | 0.303 |

在双参考 800 的 50 Hz 轨迹中，左右转向分别在 1.36、1.34 s 首次出现连续至少三帧离地且在命令期落下的脚。四个平移方向均未出现。前推的 2 s 内，四份权重的四足在全部 1,000 个物理步都承重。发布版前移 134 mm，两只后足接触点滑移路程约 96、97 mm。双参考 800 前移 89 mm，后足滑移约 20、20 mm，速度响应也减弱。滑移计算把足球角速度计入瞬时接触点速度，逐点与求解器约束速度核对，按 2 ms 积分切向速率。这个路程可以包含往返，和净位移不同。

[延长前推并更换起步状态](https://github.com/Mtrya/go2-stride/issues/643#issuecomment-7651085639)。先站 3 s，再静止或以 1.00 m/s 走 2 s，接着以 0.20 或 0.35 m/s 前推 4 s，最后归零 3 s。下表在目标段末 2 s 内统计均速及完整离足再落地次数，离足仍要求连续三帧。16 条都未摔倒，归零末秒均四足接触。

| 策略 | 静止至 0.20 | 巡航至 0.20 | 静止至 0.35 | 巡航至 0.35 |
| --- | ---: | ---: | ---: | ---: |
| 发布版 | 0.083 / 4 | 0.137 / 7 | 0.348 / 15 | 0.348 / 15 |
| 站姿教师 | 0.002 / 0 | 0.052 / 3 | 0.314 / 14 | 0.314 / 15 |
| 运动版 700 | 0.031 / 0 | 0.148 / 7 | 0.341 / 16 | 0.341 / 16 |
| 双参考 800 | 0.018 / 0 | 0.128 / 6 | 0.341 / 15 | 0.341 / 15 |

一挡 0.35 m/s 的跟踪比 0.20 m/s 好，但从静止起步时，双参考 800 的 15 次完整摆动都来自后腿。前足最大净空仅 3.6、2.8 mm，最长连续卸载 34、32 ms。按正法向力统计，前足两秒内累计滑移 469、496 mm。只计法向力超过 10 N 的时段仍有 163、168 mm，超过 20 N 时有 66、69 mm。发布版在 10 N 上的相应值为 170、183 mm。这两个力阈值只用于判断轻触是否主导结果。

另用独立 X11 窗口、XTest 和 CPU 软件渲染直接运行 `go2-demo --checkpoint "$fixture/keyboard/policy.pt" --record live`，覆盖按 C 下蹲、一挡低姿行走、松 C 起立、换挡、三轴组合、刹车、重置和高速运动。官方重放逐步复现两个片段的 673 和 291 个控制步。再用上轮存下的相同 974 步键盘指令比较四份策略，均未摔倒。双参考 800 按 C 一挡的后半段平均高度 208 mm、均速 0.225 m/s，松 C 后同挡为 0.339 m/s。程序摇杆和窗口按键都不能代替实体手柄现场验收。

## 结论

这一训练种子支持用站姿教师改变学生的站立动作，但改善对称性主要靠前腿弯曲。原通过项计数追平了运动版，保住的路线不同，三挡对等待时间仍敏感。接下来应把等高面拼接造成的卡滞与真实台阶的姿态、斜行问题分开处理。对于慢走，速度跟踪还需要前脚净空和带载滑移共同验证，尤其要分别检查从静止起步和从巡航降速的结果。

## 复跑

将下列归档均解压到 `evidence`。本次[权重、训练代码和日志、评测脚本、录像和轨迹](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-standing-reference.tar.gz)的 SHA-256 为 `4d0670a03211b07f1d350f8a7d1e3c0a0d9e5d235b8df297315bcd7d2bd62a39`。另取[运动参考及发布 0400](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-moving-reference.tar.gz)、[站姿教师及发布版评分](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-terrain-hardening.tar.gz)、[九条运动观测](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-short-continuation-retention.tar.gz)。校验值分别见[运动版](moving-action-retention.md#复跑)、[组合训练](perceptive-terrain-hardening.md#复跑)和[动作分解](short-continuation-retention.md#方法与复跑)。

在上述提交的仓库根目录运行。训练只用 Colab GPU，资格检查与正式都从同一 0400 开始。归档内 `colab` 保存本次实际输入文件名、启动脚本及各轮校验。复跑时路径可变，校验以权重内容为准。

```sh
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
initial=evidence/moving-reference/keyboard/policy.pt
teacher=evidence/terrain-hardening/colab/hardening-formal/policy-0800.pt
uv sync --locked --extra genesis
for run in qualify formal; do
    set --
    if [ "$run" = qualify ]; then set -- --num-envs 416 --iterations 32; fi
    uv run --locked --extra genesis python -m go2_stride.genesis.train --device cuda --init-policy "$initial" --config configs/perceptive-terrain-hardening.toml --moving-reference-weight 8 --standing-reference-policy "$teacher" --standing-reference-weight 1 --output "$run" "$@"
    uv run --locked --extra genesis python evidence/standing-reference/colab/verify-training.py "$run" "$initial" "$teacher"
done
```

CPU 验收直接从归档的三个候选开始。安装 FFmpeg、ffprobe、DejaVu Sans 与支持 EGL 的 Mesa，确保能获取项目固定的 Go2 模型。使用空输出目录，复用发布版开发轨迹。补充复跑从归档读取两次实际键盘输入，避免窗口调度改变按键时长。

```sh
set -eu
fixture=evidence/standing-reference
scripts=$fixture/scripts
uv sync --locked
uv pip install pillow==13.0.0
export UV_NO_SYNC=1 PYTHONPATH=src:. CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p replay/evaluation
uv run --locked go2-demo --replay "$fixture/keyboard" --output replay/live --no-video
ln -s "$(realpath "$fixture/colab")" replay/colab
ln -s "$(realpath evidence/terrain-hardening/evaluation/published)" replay/evaluation/published
for k in 0600 0700 0800; do
    bash "$scripts/evaluate.sh" "replay/colab/hardening-formal/policy-$k.pt" "replay/evaluation/$k" development
done
k=$(uv run --locked python "$scripts/select_candidate.py" replay/evaluation)
bash "$scripts/evaluate.sh" "replay/colab/hardening-formal/policy-$k.pt" "replay/evaluation/$k" final
uv run --locked python "$scripts/readout.py" replay/evaluation
bash "$scripts/supplement.sh" evidence evidence/actor-retention replay "$fixture/keyboard"
```
