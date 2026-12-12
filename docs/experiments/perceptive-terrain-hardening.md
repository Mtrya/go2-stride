# 宽速域、多布局与增益随机化能否同时改善前视巡航和站姿

**保留发布 0400。** 选中的 800 把三挡四地形、四种起步的通过数从 8/16 提到 13/16，站姿也更对称。但常规开发从 20/21 降到 15/21，预留从 17/21 降到 14/21。两拆分的高速冲坡都摔倒，补充下台阶也未通过。

## 问题与判据

[#635](https://github.com/Mtrya/go2-stride/issues/635) 检验一套组合训练能否让 [#617](https://github.com/Mtrya/go2-stride/issues/617) 的发布 0400 在三挡直行更可靠、站立更对称，并保住现有能力。[开跑前约定](https://github.com/Mtrya/go2-stride/issues/617#issuecomment-7648827579) 固定了预算、选取次序和采纳条件。本轮只检验组合效果，只有一个训练种子。

对照为同机复跑的发布 0400。先比较第 600、700、800 次更新保住的原开发 20 项和两项补充（逐级下台阶、冲刺停步）。相同则依次比较三挡四地形通过数、开发总通过数、两种站姿中较差的小腿角差相对值，最后优先较晚的快照。相对值为候选角差除以原权重相应角差，越小越好。只有选中者再跑完整预留和其他起步时刻。预留路线在之前的项目验收中已使用，本轮没有用其结果选择快照。

采纳要求开发与预留的原通过项、两项补充均保留，三挡四地形全过，站立和再起立末秒稳定着地、前后小腿角差各下降至少 25%，另需看录像并跨机器复核。持续极端遥控单列，先看是否真的到达大杆量。

## 运行配置

使用 [训练代码](https://github.com/Mtrya/go2-stride/commit/c890c6132f5118a48f470436953b75d5fc11eff0) 和 [配置](../../configs/perceptive-terrain-hardening.toml)。起点为[已发布归档](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-570-local-rerun.tar.gz)中的 `go2-570-local-rerun/570-rerun/full/policy-0400.pt`，SHA-256 为 `c53474fdd13bc56afd36e20f6b30fe5ecad297211f38c44cbb17c449890634e2`。

- 训练使用 `rough-development` 五档难度。台阶保留起点实际使用的 0.45 m/s，另三类保留 0.50 m/s。上下台阶、障碍、连续起伏、碎块直行各有八档，含 0.35、0.90、1.00、1.20 m/s。每档难度四份碎块、三份障碍布局。只对无横移和转向的指令统计各速度的采样步数。
- [增益对照](rubble-drive.md) 中只改变 Kp 或 Kd 就能翻转成败。参照 [Walk These Ways 的实现](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py#L850-L859)，每个环境独立抽取一对增益倍率，各自均匀分布于 0.9–1.1，同一机器人 12 个关节共用，训练期间固定。保留摩擦倍率 0.75–1.25。MuJoCo 仍用 Kp=40、Kd=1。[Tan 等的动力学随机化实验](https://arxiv.org/pdf/1804.10332) 提醒我们检查原任务表现的代价，所以优先保留原通过项。
- 依据[短续训的漂移对照](short-continuation-retention.md)冻结 Actor 输入均值、方差和计数。Critic 输入统计继续更新。PPO 初始学习率 0.00006、上限 0.00012，Actor 取四分之一。沿用[名义站姿代价](nominal-stance-training.md)，三轴指令连续为零满 0.24 s、目标为 0.315 m 且高度误差不超过 30 mm 时，扣除 0.30 倍的十二关节角均方偏差，每条腿名义角为 (0, 0.72, −1.42) rad。

在 Colab Tesla T4 上使用 Python 3.13.18、Genesis 1.5.0、PyTorch 2.15.0+cu132。资格检查 416 环境 × 24 步 × 32 次更新，用时 57.51 s。正式从原权重重新开始，seed 1，1024 环境 × 24 步 × 800 次更新。MuJoCo 4.1.0 验收使用 Linux x86-64 CPU、Python 3.13.11 和同版本 PyTorch。CPU 渲染使用 Mesa 软件光栅化。

## 结果

资格检查与正式训练均成功。正式用时 2149.05 s，共 19,660,800 个环境步。Genesis 读回的 1024 对 Kp、Kd 范围分别为 36.002–43.995 和 0.9000–1.0997。名义站姿代价触发 2,009,452 步。三个候选的 Actor 统计与起点逐张量相同，计数保持 388,300,800。镜像增广后 Critic 计数增至 427,622,400。

| Genesis 地形 | 八个速度档各自采到的最少至最多直行步数 | 最高档累计通过 / 失败 |
| --- | ---: | ---: |
| 台阶 | 143,286–176,521 | 9,135 / 158 |
| 障碍 | 172,800–192,000 | 6,869 / 633 |
| 连续起伏 | 139,960–182,259 | 6,108 / 0 |
| 碎块 | 142,028–184,095 | 5,871 / 57 |

最高档四份碎块各通过 1,855、1,599、1,188、1,229 次，三份障碍各通过 2,710、2,200、1,959 次。这里统计训练课程结束事件，环境分配和到达次数不同。迁移表现另看 MuJoCo。

### 选取与固定验收

| 权重 | 开发 / 21 | 补充 / 2 | 保留 / 22 | 三挡 / 4 | 预留 / 21 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 发布 0400 | 20 | 2 | 22 | 2 | 17 |
| 600 | 14 | 1 | 15 | 4 | 未跑 |
| 700 | 13 | 1 | 14 | 2 | 未跑 |
| 800 | 15 | 1 | **16** | 4 | 14 |

800 保留最多，SHA-256 为 `4d778ae973a2065873bf2b9bd0c500a92e2ff603547241f44cd79fafb2b7bc16`。三个候选均通过冲刺停步，均未通过下台阶。800 的下行没有摔倒，结束于 x=1.25 m。开发原有的障碍停步仍失败，另失去台阶左斜行、碎块变指令、前推恢复、高速冲坡和直行组。直行组仅连续起伏未过，停在 x=1.67 m。预留在原有台阶、障碍、碎块和直行组之外又失去前推恢复、高摩擦停步和高速冲坡。

持续极端遥控从 2.60 s 开始给三轴 (2.0, 0.5, 1.5) 大杆量。发布 0400 开发在 2.52 s 摔倒，未触发；预留实际执行 114 步，4.88 s 摔倒。800 两拆分分别执行 76、54 步，相对同前缀归零分支，头十步力矩差 RMS 分别为 12.55、9.86 N·m，随后在 4.12、3.68 s 摔倒。两次均有可测输入响应，不能据此主张极端指令下不摔。

### 三挡及不同起步时刻

对照 [Demo](../../src/go2_stride/demo.py) 生成的场景，逐一比对 `scene.xml`、`go2.xml` 和 `terrain.json`。从正式开发直行组取路线和判定，只把等待时间设为表中数值，直行速度取 Demo 默认三挡 1.00 m/s，持续 8 s。先比较 0.60 s，另三档等待仅用于选取后的敏感性检查。各次起步是同一路线的确定性重放，不能视为独立随机样本。

| 三挡通过时的起步等待（s） | 台阶 | 障碍 | 连续起伏 | 碎块 |
| --- | --- | --- | --- | --- |
| 发布 0400 | 0.60、2 | 0、2、3 | 0.60、2、3 | 无 |
| 800 | 0、0.60、2、3 | 0.60、2、3 | 0、0.60、2 | 0.60、2、3 |

800 在 0.60 s 起步四条都过，末秒均前进至少 0.96 m。立即起步时，障碍先在 x=1.63 m 越出侧界，碎块最远只到 x=1.45 m。等待 3 s 后，连续起伏最远到 x=2.45 m。这两条未完成的高度场路线末秒都前进不足 1 mm。

在第 600 次快照上，四条三挡路线都能过，换回 0.90 m/s 碎块直行就停在 x=2.184 m，末秒仅前进 2 mm。发布 0400 恰好相反，0.90 m/s 能走到 x=6.566 m，1.00 m/s 最远 x=2.168 m。四条轨迹的场景文件逐字节一致，同一权重的两条指令仅纵向速度不同。同为等待 0.60 s，1.00 m/s 的通过不能代表相邻速度也稳定。

600 的高速冲坡在 2.66 s、x=4.51 m 摔倒。逐级下台阶给定 0.34 m/s 时未摔倒，但最远只到 x=1.07 m，未到 1.96 m 终点。这两个失分和碎块停滞需要分开看。

### 站姿与变速

固定零速，目标高度按 0.315、0.20、0.315 m 各保持 3 s。取每段末秒 50 帧，分别求前腿和后腿两侧小腿关节平均角，取两均值之差的绝对值。四足接触按积分后姿态测量。俯仰另取正式开发站立 2 s 末帧。

| 权重 | 站 / 蹲 / 再起立均高（mm） | 站 / 再起立小腿角差（rad） | 静止俯仰 |
| --- | ---: | ---: | ---: |
| 发布 0400 | 301 / 206 / 304 | 0.729 / 0.796 | −16.1° |
| 600 | 296 / 212 / 297 | 0.286 / 0.366 | −6.3° |
| 700 | 296 / 203 / 296 | 0.226 / 0.247 | −5.0° |
| 800 | 299 / 205 / 300 | 0.259 / 0.289 | −5.6° |

四份权重三个测量窗口均为 100% 四足着地。800 站立和再起立角差比原权重分别小 64.5%、63.7%。正式开发站立评分窗内，800 没有抬足，机身水平速度 RMS 为 4.8 mm/s。下图上行为发布 0400，下行为 800，均取名义站立第 3 s 末同一组相机。

![发布 0400 的站立三视角](assets/perceptive-terrain-hardening/published-0400.png)

![组合续训 800 的站立三视角](assets/perceptive-terrain-hardening/trained-0800.png)

从 0400 到 800，站立时前小腿均值由 −1.254 变为 −1.530 rad，后小腿由 −1.983 变为 −1.789 rad。角差缩小的 0.470 rad 中，约 59% 来自前腿弯得更多。躯干更平，后腿有伸展，机身均高略降。仅看前后角差会高估站姿变挺拔的程度。

[发布 0400 变速录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-published-0400-gait.mp4)和 [800 变速录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-hardening-0800-gait.mp4)各 12 s，包含三视角与最近一秒的接触记录。加上归档中的静止片段，逐控制步核对了 1,400 帧的机身位置、速度、足端位置和接触。下表按每段末秒取 50 帧。对角支撑只计恰有一对对角足接触的帧。

| 指令（m/s） | 发布 / 800 实测均速（m/s） | 发布 / 800 对角支撑 | 发布 / 800 四足腾空 |
| ---: | ---: | ---: | ---: |
| 0.40 | 0.394 / 0.343 | 40% / 16% | 0 / 0 |
| 0.90 | 0.848 / 0.874 | 72% / 66% | 0 / 0 |
| 1.50 | 1.460 / 1.450 | 82% / 84% | 0 / 0 |
| 2.00 | 1.985 / 1.945 | 88% / 82% | 0 / 0 |
| 2.80 | 2.803 / 2.723 | 68% / 66% | 16% / 18% |

800 在 3.50 s 由左前、右后支撑，3.62 s 切换为右前、左后。9.50 s 四足均离地，9.56 s 左前、右后着地。高速仍可见对角支撑与短暂腾空交替。慢走时抬脚偏低，800 虽把摆动最高净空从 9.6 提到 21.0 mm，但未接触样本中仍有 88.6% 同时满足净空低于 15 mm、水平足速高于 0.1 m/s。这个指标提示低摆足，不能直接计作拖地。

### 高度场上的接触

按[碎块驱动检查](rubble-drive.md)逐控制步重放两拆分、三挡及其他起步中使用高度场的 22 条路线。每次先逐值核对机身位置、姿态和末子步力矩，再查末子步求解结果。跟踪同一足与高度场同时出现的两个接触，要求各自法向力至少 10 kN、单位法向竖直分量的绝对值不超过 0.1、两法向点积不大于 −0.99。这个描述指标不参与评分或选取。

两份权重各重放 11,710 个控制步。发布 0400 的 7 条失败和 800 的 8 条失败都在最后 50 帧持续出现这类接触，其余 29 条通过路线全程未检出。800 在三挡恢复的碎块路线上也没有检出。这个对应关系有助于区分卡滞和转向、跟踪失分，不足以判定卡滞的起因。

原权重在碎块等待 2 s、3 s 后起步，第一次出现上述接触分别在 3.498 s、4.498 s。右前足球心在表面以下 7.94、7.45 mm，脚心投影和半径 22 mm 圆周上 16 个采样点等高。为判断是否必须踩在高差边缘，把同半径单球放回两处实测位置。原高度场重现接触距离与法向，把整张高度场设为同一局部高度仍有相反的水平法向，换为等高平面则消失。把球心提到表面上方 10 mm 时，三种几何均无该组合。

这符合 [MuJoCo 高度场的三棱柱表示](https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-hfield)与[维护者对球体陷入高度场的解释](https://github.com/google-deepmind/mujoco/issues/2883)。[Extreme Parkour 的边缘代价](https://arxiv.org/pdf/2309.14341)启发了对落脚附近高差的核对。上述两例说明即使没有台沿，深陷的足也能遇到相反法向。单球检查只检验接触几何，不能推断整机如何进入这种姿态，也没有据此改变正式模型或计分。

## 结论

组合训练改善了站姿角差和三挡起步覆盖，未达到替换条件。Actor 输入统计保持不变仍失去原通过项。训练中连续起伏最高档没有记录失败，MuJoCo 中仍会在相邻速度或不同等待后卡滞。该种子、这台 Linux 主机和这些确定性路线的结果无法证明跨设备稳健，也无法分离各训练改动的独立贡献。

建议下一轮在相同训练分布和预算下约束非零运动指令的动作漂移，检验能否保住原路线，同时允许零指令下单独改进姿态。发布标记和固定预设均未改动，采纳仍在 [#617](https://github.com/Mtrya/go2-stride/issues/617) 跟进。

## 复跑

[训练、验收、脚本、录像和三视角图](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-terrain-hardening.tar.gz) 的 SHA-256 为 `d408954279bf4ccc4163b9355d9719aab5b7b537d9b3156aba8185becbe7e504`。将它和发布归档分别解压到 `evidence`、`published`。训练目录内的 `hardening-source.tar.gz` 保留实际训练源码，`hardening-formal` 内含日志、所有快照和安装后参数。验收目录内保留 CSV、评分、选取表、视频和复核结果。场景由固定版本重新生成。

从仓库根目录执行。训练命令仅用于 Colab GPU，在该环境放好上述归档和代码后运行。只有资格检查覆盖环境数和更新次数。

```sh
set -eu
start=published/go2-570-local-rerun/570-rerun/full/policy-0400.pt
fixture=evidence/terrain-hardening
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
uv sync --locked --extra genesis
for run in qualify formal; do
    set --
    if [ "$run" = qualify ]; then set -- --num-envs 416 --iterations 32; fi
    uv run --locked --extra genesis python -m go2_stride.genesis.train --device cuda --init-policy "$start" --config configs/perceptive-terrain-hardening.toml --output "$run" "$@"
    uv run --locked --extra genesis python "$fixture/colab/verify-training.py" "$run" "$start"
done
```

本机 CPU 验收从下载的快照开始。需要 FFmpeg、ffprobe、DejaVu Sans 和支持 EGL 的 Mesa。首次运行需要能获取仓库固定版本的官方 Go2 模型。使用新的输出目录。

```sh
set -eu
start=published/go2-570-local-rerun/570-rerun/full/policy-0400.pt
fixture=evidence/terrain-hardening
scripts=$fixture/scripts
weights=$fixture/colab/hardening-formal
uv sync --locked
uv pip install pillow==13.0.0
export UV_NO_SYNC=1 PYTHONPATH=src:. CUDA_VISIBLE_DEVICES=""
mkdir replay
bash "$scripts/evaluate.sh" "$start" replay/published development
for k in 0600 0700 0800; do
    bash "$scripts/evaluate.sh" "$weights/policy-$k.pt" "replay/$k" development
done
pick=$(uv run --locked python "$scripts/select_candidate.py" replay)
bash "$scripts/evaluate.sh" "$start" replay/published final
bash "$scripts/evaluate.sh" "$weights/policy-$pick.pt" "replay/$pick" final
uv run --locked python "$scripts/surface_normals.py" replay/published
uv run --locked python "$scripts/readout.py" replay
```
