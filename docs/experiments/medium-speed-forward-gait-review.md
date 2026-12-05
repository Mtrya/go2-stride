# 主候选中速直行的支撑时序

[#305](https://github.com/Mtrya/go2-stride/issues/305) 复放主训练起点 `training/policy-0900.pt` 与候选 `policy-entry-0100.pt`。两份权重走同一平地固定路线，先停 1 s，接着以 +0.50 m/s 前进 6 s，最后停 1 s。使用 MuJoCo 4.1.0 的 Go2 固定路线评估，物理回放与足端记录频率为 50 Hz，25 fps 视频采用稍高的斜侧视角。两份都完成 400 步且无摔倒。 [起点权重](https://github.com/Mtrya/go2-stride/releases/tag/joint-ppo-yaw-tracking-t4) · [当前候选](https://github.com/Mtrya/go2-stride/releases/tag/left-turn-reference-windows-t4)

## 支撑和摆动

按整个 6 s 前进段的 300 帧计数，下面各列只含所列的两足，三足支撑时段另外计数。用第 2–7 s 的接触时序复核相位。双腿的落足差为第一足每次触地至第二足最近一次触地的绝对时间差，取中位数；有效触地需要前后各至少 40 ms 的离地与支撑。Chong 等的接触时序图用对角腿的相位关系区分小跑，从这个定义出发，本次同时量化对角足、双前足和双后足的落足差。 [接触时序与步态分类](https://doi.org/10.1088/1748-3190/ac6b1b)

| 权重 | 仅左前＋右后 | 仅右前＋左后 | 仅双前 | 仅双后 | 左前／右后落足差 | 右前／左后 | 双前 | 双后 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 起点 900 | 50 | 2 | 60 | 127 | 80 ms | 100 ms | 0 ms | 40 ms |
| 候选 100 | 53 | 1 | 69 | 113 | 100 ms | 100 ms | 20 ms | 60 ms |

候选四足触地周期的中位数均约 220 ms，两个对角落足差均接近半个周期。两前足在 2.16／2.18 s、2.40／2.40 s 和 2.62／2.64 s 相继触地。围绕第一个例子，2.08 s 起两后足支撑，2.18 s 两前足落地时左后足仍接触，2.20 s 转为双前足支撑；2.30 s 又形成双后足支撑。主要节奏是前半身与后半身接力，左前与右后之间经常出现短暂单组对角支撑。

| 权重 | 四足摆动时间中位数（ms） | 支撑滑速中位数（m/s） | 四足接触比例 | 实测前速中位数 |
| --- | --- | --- | --- | ---: |
| 起点 900 | 100／140／100／100 | 0.043／0.284／0.112／0.026 | 54%／36%／60%／61% | 0.494 m/s |
| 候选 100 | 100／140／100／80 | 0.052／0.238／0.120／0.023 | 60%／35%／52%／62% | 0.482 m/s |

顺序为左前、右前、左后、右后。支撑滑速取相邻接触帧间球心在世界系的水平位移除以 20 ms。两个权重都有规则落足周期，右前足的支撑滑速明显高于另三足。候选的这段开发平地前进仍缺少目标中的两组对角轮替。

## 训练侧对照

用相同权重、20 ms 周期与指令，在 Colab T4 的 Genesis 1.5.0 单环境确定性复放，脚端摩擦比例固定为 1.0。两份也各跑满 400 步。Genesis 以足端链接竖直力大于 1 N 计接触，MuJoCo 以脚球外部碰撞计接触。两边各自的配对时序都显示前后接力。候选在 Genesis 中仅双前／仅双后为 74／106 帧，仅两组对角为 47／3 帧；双前触地差 0 ms，双后 60 ms，两组对角各 80 ms。起点相应支撑帧数为 69／105／47／3。 [双端原始轨迹、录像和标注帧](https://github.com/Mtrya/go2-stride/releases/tag/medium-speed-forward-gait-review-t4)

Genesis 现有前进奖励为每个恰好由任一对角足支撑的控制步加分。录像和训练侧回放均显示，连续的前后交替可以穿过同一组对角支撑而累计这项奖励。可检验的下一步是保持前进触发范围与任务奖励，单独比较两组对角交替的时序奖励，并用相同录像、落足差和滑速复核。两次复放的范围限于 +0.50 m/s 开发平地。

## 复跑

检出 [执行源码](https://github.com/Mtrya/go2-stride/commit/52a985668e2124518aab62285e8456ade33f259f)，从发布包解压脚本与原始轨迹。MuJoCo 带 EGL 和 FFmpeg；Genesis 用 CUDA。

```bash
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH="$PWD/tools" uv run --locked python /path/to/replay.py /path/to/policy-0900.pt /path/to/policy-entry-0100.pt /path/to/results
uv run --locked --extra genesis python /path/to/genesis-forward.py /path/to/policy-entry-0100.pt /path/to/genesis/entry-0100
python /path/to/analyze.py /path/to/results/training-0900 /path/to/results/entry-0100
```
