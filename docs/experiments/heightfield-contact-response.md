# 足端接触时间常数如何影响高度场上的卡足？

**从重置起把四足接触时间常数从 20 ms 改为 5 ms，14 条卡滞全部恢复，31 条原通过路线保住了 29 条。** 在首次异常前 40 ms 从相同状态重放，单改涉事足消除 14/14 条异常，改对角足消除 5/14 条。两个结果都达到[事先登记的判据](https://github.com/Mtrya/go2-stride/issues/641)。建议团队单独复核接触模型。正式验收、权重和遥控默认值保持原样。

[同步录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-foot-contact-response.mp4) · [逐步轨迹、状态、对照表与脚本](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-foot-contact-response.tar.gz) · [接触问题讨论](https://github.com/Mtrya/go2-stride/issues/639) · [鲁棒性任务](https://github.com/Mtrya/go2-stride/issues/617)

## 问题与判据

[先前验收](perceptive-terrain-hardening.md#高度场上的接触)发现同一足球被几乎相反的水平接触法向夹住。单球放在等高高度场中也能出现这种几何关系。整机有反馈，改动一只脚也可能扰动其余落点。这次分开问两个问题。

1. 在相同状态、相同关节目标下，调整涉事足的接触响应是否特别有效？若提前 40 ms 只改该足能在整个短窗消除至少 10/14 条异常，且比只改对角足多至少 4 条，支持有局部影响。另看提前 4 ms 的结果。
2. 从相同重置状态出发，策略根据新轨迹闭环行动，四足同时调整能否减少整程卡滞？若至少 7/14 条失败恢复，且保留原通过项至少 28/31，提请团队讨论独立校准。

所有比较用开发路线。异常指同一物理步、同一足与高度场之间，至少两处接触的法向力各不低于 10 kN，两个单位法向的竖直分量绝对值均不超过 0.1，点积不大于 −0.99。按[逐点接触解](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-contactforce)取值。方向相反的分量会抵消，单点峰值不能解读为足端合力。

## 运行配置

[代码版本](https://github.com/Mtrya/go2-stride/commit/ea749e53af13b1036f3a29154d86a1f0e5361d7b)在 Linux x86-64 CPU、Python 3.13.11、MuJoCo 4.1.0、PyTorch 2.15.0+cu132 下运行，Torch 两线程。地形为 `rough-development`，种子 4919。每个策略用常规连续起伏、碎块、左推、前推、低摩擦五条，起伏和碎块的标准直穿各一条，再在这两种地形各以 1.00 m/s 直行，起步前分别等 0、0.60、2、3 s。共 3 × 15 条。复用同一布局与相近起步条件，数量用来描述配对得失，不能解释为独立抽样的泛化概率。

| 冻结策略 | 权重在输入归档解开后的相对路径 | SHA-256 |
| --- | --- | --- |
| 发布 0400 | `moving-reference/keyboard/policy.pt` | `c53474fdd13bc56afd36e20f6b30fe5ecad297211f38c44cbb17c449890634e2` |
| 无约束 800 | `terrain-hardening/colab/hardening-formal/policy-0800.pt` | `4d778ae973a2065873bf2b9bd0c500a92e2ff603547241f44cd79fafb2b7bc16` |
| 运动约束 700 | `moving-reference/colab/hardening-formal/policy-0700.pt` | `dc5478eead17bf73a60c50036f3e1588e9e483211e14458a951af0ffe87027b4` |

[MuJoCo 维护者的单球例子](https://github.com/google-deepmind/mujoco/issues/2883)给出了 5 ms 的对照值。[高度场碰撞](https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-hfield)使用三棱柱。[接触参数的组合规则](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters)决定了改哪一侧。半径 22 mm 的足球优先级为 1，高度场和地面为 0。独立副本只替换指定足球的 `solref[0]`，保留阻尼比 1、`solimp=(0.015, 1, 0.022, 0.5, 2)`、几何和摩擦。核对原模型与对照模型编译出的其他数组相等，逐次读取实际足与高度场接触的 `solref`。从重置起改四足也会影响接近段的平地接触，故另做短窗。

使用原验收入口 `tools.eval_acceptance.evaluate_case`。控制周期 20 ms，物理步长 2 ms，Kp=40、Kd=1。原模型 45 条的速度、足端和机身共 135 份 CSV 与[组合训练](perceptive-terrain-hardening.md)及[运动约束训练](moving-action-retention.md)归档逐字节相同，协议、判分、分段和终止状态一致。另在两组各 23,205 个控制周期中回放策略，逐帧核对机身位置、四元数和末步扭矩。每个物理步在刷新位置前读取求解结果，记为积分前时刻。每十步取末步可完全还原原来的首次异常、步数、末秒计数与峰值。逐步检查比原采样早 0–16 ms 发现异常。

## 结果

### 从同一状态只改一只脚

以每条原始卡滞首次满足判据的物理步为零点。恢复[积分状态](https://mujoco.readthedocs.io/en/stable/programming/simulation.html#integration-state)，包含求解器热启动。各分支沿用原逐周期关节目标、外力和更新节拍，PD 按本分支实时反馈计算扭矩。检查至 +120 ms，含首尾分别 81 和 63 个物理步。原样分支逐步复现积分状态、接触数量、峰值及相反法向记录。只要任何足出现一次符合判据的接触，该短窗即计为未消除。

| 提前量 | 分支 | 全窗消除 | 末 10 步持续有异常 | 机身前移中位数 | 窗内单点峰值中位数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 40 ms | 原样 | 0/14 | 14/14 | 59.0 mm | 324.6 kN |
| 40 ms | 只改涉事足 | 14/14 | 0/14 | 159.8 mm | 375 N |
| 40 ms | 只改对角足 | 5/14 | 9/14 | 61.3 mm | 324.5 kN |
| 4 ms | 原样 | 0/14 | 14/14 | 25.8 mm | 324.6 kN |
| 4 ms | 只改涉事足 | 10/14 | 4/14 | 125.2 mm | 3.12 kN |
| 4 ms | 只改对角足 | 0/14 | 14/14 | 24.2 mm | 324.6 kN |

提前 40 ms 时，涉事足比对角足多消除 9 条。对角足在零点前原轨迹上有高度场负载的 11 条中，改涉事足消除 11 条，改对角足消除 4 条。对角足干预有时也能改变结果，其他支撑和落点同样有影响。

事后用垂直射线核对球心所在水平位置的地表高度。提前 40 ms，涉事足球心高出地表 45.84–107.67 mm。到零点，14 条球心都低于地表，深 0.33–17.83 mm。提前 4 ms 时，4 条未能消除的轨迹已有满足方向条件的接触，单点力尚未达到 10 kN。此时调短时间常数，这 4 条都在零点前越过力阈值，最高一处达 5.19 MN。另有一条球心已低于地表 2.31 mm，当时还没有相反法向，仍能消除。几何信号是在看到短窗结果后复查的，未作为预测器验证。这个对照不支持在检测到大力后临时切换参数。

### 重置后全程闭环

| 策略 | 20 ms 通过 | 5 ms 通过 | 恢复 | 原通过仍通过 | 新失分 |
| --- | ---: | ---: | ---: | ---: | --- |
| 发布 0400 | 10/15 | 14/15 | 5/5 | 9/10 | 低摩擦速度跟踪 |
| 无约束 800 | 10/15 | 15/15 | 5/5 | 10/10 | 无 |
| 运动约束 700 | 11/15 | 14/15 | 4/4 | 10/11 | 碎块停步 |
| 合计 | 31/45 | 43/45 | 14/14 | 29/31 | 2 条 |

两组都没有摔倒。原模型 14 条未完成路线的最后一秒，全部 500 个物理步都有相反法向，另外 31 条全程未检出。整组 232,050 步中有 43,356 步检出，足与高度场间的单点峰值达 326.35 kN。5 ms 副本的 45 条路线都抵达终点，232,050 步均未检出，峰值为 490 N。两条新增失分都发生在已经能走完的路线。

- 发布 0400 的低摩擦接近段，前向速度均方根误差从 0.086 增到 0.197 m/s。右斜行段的侧向误差从 0.050 增到 0.146 m/s。
- 运动约束 700 的碎块停步，评分窗四足同时着地由 100% 降到 0%，抬脚从 0 增到 1 次。水平速度均方根只有 0.0066 m/s，仍未满足静止要求。

[录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-foot-contact-response.mp4)用发布 0400，等待 0.60 s 后走碎块。开头左右两栏分别为原模型与四足 5 ms，末秒机身沿 x 前移 0.5 mm 与 982 mm。9.60 s 起为提前 40 ms 的重放，13.84 s 起为提前 4 ms 的重放。三栏依次为原样、只改左后足、只改右前足。短窗画面以 1/20 速度播放，地形半透明以便看清橙色左后足，红条记录相反法向，灰线对应原始 2.982 s。录像使用记录的实际关节与机身位姿。曲线为左后足在高度场上的最大单点法向力，对数坐标下限 1 N。

## 结论

已复现的高度场卡足对接触响应高度敏感。相同关节目标下，改变涉事足的接触响应比改变对角足更常消除异常，且在进入相反法向的几何状态前干预更有效。从重置起统一改四足时，原有卡滞也全部消失。这个结果足以把该类卡滞从普通的速度、站立和越障失分中分列，避免把 14 条全部当作训练速度分布不足的证据。

5 ms 来自单球对照，没有用真实 Go2 的材料或落足实测做标定。它改变了原能通过的速度和支撑表现，也会改变入场姿态。这里没有检验其他地形的整套验收、跨设备一致性或预留泛化。建议团队先用与路线得分独立的落足载荷和压入量校准接触参数，再决定是否统一复核全部基线。现阶段继续按原模型评估，训练资源优先处理有独立证据的台阶、停稳和站姿缺口。

## 复跑

在上面的提交根目录运行。需要 GitHub CLI、uv、FFmpeg、DejaVu 字体及 EGL 软件渲染。两份输入归档包含原始权重和已交付轨迹。脚本只索引上面的 15 条开发路线。请用空的输出目录，解压后的 `foot-contact-response` 保留作参考。

```bash
set -eu
repo=Mtrya/go2-stride
tag=go2-570-local-rerun
work=$(mktemp -d)
for name in terrain-hardening moving-reference foot-contact-response; do
    gh release download "$tag" --repo "$repo" --pattern "go2-$name.tar.gz" --dir "$work"
done
(
    cd "$work"
    sha256sum -c <<'SHA256'
d408954279bf4ccc4163b9355d9719aab5b7b537d9b3156aba8185becbe7e504  go2-terrain-hardening.tar.gz
3f76223161f3fc323c3cbb66e78f0b1675bdd4a40adccb013c07e2940fe98c4d  go2-moving-reference.tar.gz
d1bbeee7bd64826ff0346c430d2c4ab7f8e30527fa2b16ec25bd84ff3e94f6b2  go2-foot-contact-response.tar.gz
SHA256
    for name in terrain-hardening moving-reference foot-contact-response; do
        tar -xzf "go2-$name.tar.gz"
    done
)
uv sync --locked
uv pip install pillow==13.0.0
export UV_NO_SYNC=1 PYTHONPATH=src:. CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=4 EGL_PLATFORM=surfaceless
scripts="$work/foot-contact-response/scripts"
out="$work/replay"
uv run --locked python "$scripts/courses.py" "$work" "$out/routes"
uv run --locked python "$scripts/trace.py" "$work" "$out/routes"
uv run --locked python "$scripts/count.py" "$out"
uv run --locked python "$scripts/geometry.py" "$out"
uv run --locked python "$scripts/film.py" "$out" "$work/compare.mp4"
diff -u "$work/foot-contact-response/findings.json" "$out/findings.json"
```

`courses.py` 会重新生成场景并逐字节检查原轨迹，跨机浮点差异可能使它提前停止。此时先比对对应策略、路线和文件，不能把未复现原轨迹的分支并入配对计数。归档内的 `comparisons.csv` 列出 45 对路线，`events.csv` 列首次异常，`windows.csv` 列 84 条短窗，`geometry.csv` 列三处时点的球心与接触方向。`routes/<策略>/<分组>/<路线>/reactions.npz` 记录逐步峰值、接触数和配对，配对列依次为物理步序号、足序号、两组三维法向和两个法向力。足序为 FL、FR、RL、RR，序号从零开始。卡滞目录的 `inputs.npz` 保留积分状态、关节目标、外力和增益，`fork-*` 保留各分支的位姿与读数。可直接用归档内的 `count.py` 对解压副本重新汇总，无需生成场景。
