# Go2 Stride 技术报告

**同一份策略从 Genesis 迁移到 MuJoCo，能走过哪些地形，又在哪些动作上失效？** 我们在两个仿真器之间复用训练得到的网络、归一化统计和关节控制约定。默认的前视策略 0400 在本次 Linux CPU 验收中通过 20/21 项开发测试和 17/21 项预留测试。它能在平地站稳、蹲起、对角小跑和冲刺，能连续上下 120 mm 台阶，但在离散障碍上停步时仍会抬脚。本文只报告仿真结果，尚无实体 Go2 验证。

[直接运行](../README.md#try-the-current-policy) · [前视录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-report-0400.mp4) · [纯本体录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-report-v3.mp4) · [两份权重的评测记录](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-report-replay.tar.gz) · [项目验收目标](../GOAL.md)

## 一条从指令到足端的控制链

操作者给出前后、横移、偏航和目标机身高度。两份权重均支持前后 −1.0 到 2.8 m/s、横移 ±0.5 m/s 和偏航 ±1.5 rad/s，可同时输入。高度范围在纯本体 v3 上为 0.20–0.32 m，在 0400 上为 0.16–0.32 m。范围描述接口能接收的指令，跟踪效果由实测速度与高度判断。

1. **采样。** [Genesis 环境](../src/go2_stride/genesis/env.py)并行推进机器人，按课程在坡面、台阶、离散障碍、连续起伏和错落碎块上采样。穿越、转向、停步对应不同的运动要求。上行登顶并不涵盖下楼，训练日志也[分开计数](training.md#stair-outcomes-and-descent)。
2. **观测。** 两个 Actor 共享 46 个本体与指令输入。三轴指令、角速度和重力投影各 3 维，关节位置相对名义角的偏移、关节速度、上一动作各 12 维，另加目标高度。Actor 不直接读取机身线速度。训练时 Critic 可以利用额外状态。[共享接口](../src/go2_stride/interface.py)
3. **前视。** 0400 另取随航向旋转的 16 × 10 个地面高度，纵向 −0.4 到 1.1 m，横向 ±0.45 m。[MuJoCo 测高](../src/go2_stride/mujoco/height_sensor.py)向静态可碰撞地面投射竖直射线。[编码器](../src/go2_stride/rl/policy.py)用两层卷积、平均池化和线性投影得到 24 维特征，再与本体输入拼接。测量依赖仿真几何，真实传感器的遮挡和标定误差仍需单独验证。
4. **学习。** 团队用 PyTorch 实现[轨迹缓存、广义优势估计和 PPO 更新](../src/go2_stride/rl/ppo.py)。优势估计用未来的时序差分残差衡量当前动作的相对收益，策略更新时裁剪新旧动作概率比对应的替代目标。训练回报衡量配方内的优化进展，跨策略选型看固定指令回放。
5. **执行。** 每 20 ms 更新一次。按左前、右前、左后、右后顺序将 12 维动作限到 ±1，乘以 0.85 rad 加到名义角上，由关节位置和速度反馈驱动。迁移时[加载权重和控制参数](../src/go2_stride/mujoco/control.py)，不在 MuJoCo 微调。

### 公开版本的训练来源

| 策略 | 如何得到 | 可复查的版本 |
| --- | --- | --- |
| 纯本体 v3 | 先用低中速和较低地形训练 1,000 次，再扩展速度和地形训练 1,800 次，发布第二阶段第 1,600 次 | [训练记录](experiments/proprio-v3-training.md) · [配置 A](../configs/proprio-v3-stage-a.toml) · [配置 B](../configs/proprio-v3-stage-b.toml) · [权重](https://github.com/Mtrya/go2-stride/releases/tag/go2-556-proprio-v3) |
| 前视 0400 | 从先前的前视权重续训 800 次，每 100 次保存，按开发验收选出第 400 次 | [起点、版本与训练日志](experiments/perceptive-final-local-rerun.md) · [配置](../configs/perceptive-v2-stage-c-flight-085.toml) · [权重](https://github.com/Mtrya/go2-stride/releases/tag/go2-570-local-rerun) |

两条线的训练历史、观测和网络结构均不同。比较成品能回答选择哪个演示入口。要检验前视信息本身的作用，还要在同一个网络上改变输入。

## 从公开权重复跑

在[验收代码 4debe53](https://github.com/Mtrya/go2-stride/tree/4debe531abfb23e98f25faca1d9c681c53644d1a) 上，用空权重缓存分别启动默认入口与 `--policy proprioceptive`。两份权重的 SHA-256 均与[固定预设](../src/go2_stride/demo_presets.toml)一致，六地形各 150 个控制步均输出有限值。随后在原始接触设置运行[完整验收器](../tools/eval_acceptance.py)。每个分集按 21 个固定用例计数，包含四项高速或穿越压力测试。下楼、冲刺后停步及极端输入单列。预留参数与开发参数分开，历史版本也用过这些预留场景。

| 公开权重 | 开发 | 预留 | 下楼 / 冲刺后停步 | 开发集的代表性缺口 |
| --- | ---: | ---: | --- | --- |
| 纯本体 v3 | 11/21 | 8/21 | 通过 / 通过 | 多轴变速、低姿行走、台阶、碎块、前推 |
| 前视 0400 | 20/21 | 17/21 | 通过 / 通过 | 离散障碍途中停步 |

v3 能在平地蹲下，蹲姿高度均方根误差为 6.2 mm，但低姿态行走仍有速度跟踪误差，整项高度控制失分。0400 蹲姿误差为 0.9 mm，整项通过。两者的高度指令下限不同，应结合各自能执行的范围解读。

0400 开发集唯一常规失分是离散障碍。途中停步窗口四足同时着地 84%，抬脚两次。平地站立窗口对应值为 100% 和零次，水平速度均方根仅 3.5 mm/s。基础站立能力无法保证在障碍边缘也能找到稳定落脚点。[不同位置的停步对照](experiments/obstacle-stop-placement.md)

预留集的 0400 未过台阶、离散障碍、碎块和综合直穿。与[原发布评测](experiments/perceptive-final-local-rerun.md)相比，开发碎块由失败变为通过，预留碎块由通过变为失败，预留前推由失败变为通过。两次预留总分都是 17/21，具体失败项已有变化。机器、软件版本与接触状态有多处差别，不能从这两次运行定位唯一原因。

### 操作者持续给大指令时

极端测试先静止 2 s，再以 2 m/s 前进 0.60 s，然后同时要求前进、横移和偏航。0400 在开发台阶第 2.52 s 跌倒，没进入组合指令段，无法判断该段是否响应。预留台阶记录到 114 步组合指令，前十步与相同前缀后改给零指令的关节力矩差为 14.83 N·m RMS，4.88 s 跌倒。响应和存活是两个问题。平地另做配对，前 30 步的平均速度差为前进 1.28 m/s、横移 0.19 m/s、偏航 1.29 rad/s，三个方向与输入一致。v3 在两组台阶上都提前跌倒，平地横移差为 −0.053 m/s，未显示出正向横移响应。

### 速度和步态一起看

在 `sprint-stop` 中，每档保持两秒，统计后半段 50 个控制步。速度取机身前向速度均值。独占对角支撑分别统计仅左前与右后、仅右前与左后着地的占比。腾空要求同一采样时刻四足均未接触。

| 权重 | 0.40 m/s 实测 | 0.90 m/s 实测 | 小跑独占对角支撑 | 2.80 m/s 实测 | 冲刺腾空 | 最后停步四足着地 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 纯本体 v3 | 0.463 | 0.945 | 28% / 14% | 2.941 | 0/50 | 100% |
| 前视 0400 | 0.394 | 0.848 | 34% / 38% | 2.803 | 8/50 | 100% |

两份策略都通过冲刺后停步。[评分规则](../tools/eval_acceptance.py)检查各足摆动次数和离地占比，没有要求四足同时离地。下图取冲刺的同一时刻 9.56 s。0400 的四条接触带同时出现空白，v3 仍有脚支撑。50 Hz 采样无法排除两帧之间短暂腾空。

![0400 的侧面、前斜和后斜视角，底部为过去一秒的四足接触，9.56 秒四足均离地](assets/0400-sprint.png)

![v3 的同一时刻仍有支撑足，机身速度高于目标](assets/v3-sprint.png)

慢行的局限恰好相反。0400 在 0.40 m/s 段速度接近目标，但前足接触条长时间连续。[一挡滑移对照](experiments/crossing-action-reference.md)显示了负重前移现象，不能从速度误差推断迈步自然。

## 为什么保留 0400

[两轮正式续训](experiments/final-continuation.md)共增加 4,800 次更新。第一轮 5600 解决了起点 3200 默认三挡下楼前翻的问题。第二轮按原始开发场景冻结 7200，它在 70 和 120 mm 两种高度各登顶 6/6，站立时前后小腿均角差从 0400 的 0.729 rad 降到 0.019 rad。但 0400 通过的 22 项中，7200 只保住 18 项，前推还新增了跌倒。冻结后的预留为 15/21。两轮到此结束，候选可独立下载，默认不变。

同一策略在演示和验收中也会给出不同结果。[演示场景](experiments/demo-contacts.md)让踏面在相邻级下方延伸，并在起伏与碎块场景把足端接触时间常数从 20 ms 调到 5 ms。对四地形、五种直行速度，0400 从原始的 12/20 变为演示的 18/20，7200 从 13/20 变为 19/20。后者仍会在 1 m/s 离散障碍上偏出路线。要与固定验收对照，使用 `go2-demo --original-contacts`，并保持指令和地形一致。

## 两项探索改变了什么判断

**更早的历史能否改善当前控制？** [早期 GRU 对照](experiments/multiaxis-history-comparison.md)在部分速度跟踪任务上看到收益。[全指令实验](experiments/exploration1-streaming-state.md)用相同预算训练无状态、窗口和流式状态空间模型。累计 1,800 次更新分别通过 7、1、4 项，2,400 次时为 5、6、7 项，排序随检查点变化。进一步固定物理状态、指令和最近四帧，只替换更早的历史。四个变速事件的动作确有变化，但在变速、地形与外力共八个事件中，没有一次使后续半秒归一化速度误差降低至少 0.05。现有单种子证据不足以让流式模型替换本体基线。

**首次触地前的调整是否带来通过收益？** [0400 台阶和障碍消融](experiments/perceptive-final-local-rerun.md)把 160 个高度全程替换为基座下的单点地面高度，碰撞几何保持不变。真实前视在 120 mm 台阶完成 467 步，填平分支在第 294 步跌倒。整程遮蔽会逐步改变状态，因此另做两类对照。

- [3200 的单帧干预](experiments/stair-preview.md)在首触前约 80 ms 从同一状态分支。六次起步中，真实前视让首触足在共同触前帧前移至少 2 mm 的有六次，抬高至少 2 mm 的有五次。真实、单帧填平、整程填平、首触后才填平和纯本体 v3 分别登顶 5、6、0、0、0 次。首触后继续读到台阶信息也很重要。触前足端伸得更远，并不能单独解释登顶收益。
- [0400 的七个碎块布局](experiments/rough-preview-causal.md)中，真实前视、整程填平、纯本体 v3 在原始接触下走完 5、2、3 条，在演示接触下走完 7、6、4 条。真实前视有可测的触前作用，但通过收益大小依赖布局和接触设置。不能把台阶上的结果直接推广到所有崎岖地形。

## 复查方法

本次使用 Linux x86-64、Python 3.13.11、MuJoCo 4.1.0、NumPy 2.5.5、PyTorch 2.15.0+cu132，推理在 CPU 上完成。已安装 uv 和 GitHub CLI、具备仓库读取权限时，在上述版本的仓库根目录运行以下命令。录像依赖 Mesa EGL、FFmpeg、ffprobe 和 DejaVu Sans 字体。

```sh
set -eu
uv sync --locked
uv pip install pillow==13.0.0
export GO2_STRIDE_CACHE_DIR="$(mktemp -d)"
gh release download go2-570-local-rerun -p go2-report-replay.tar.gz -D "$GO2_STRIDE_CACHE_DIR"
bundle="$GO2_STRIDE_CACHE_DIR/go2-report-replay.tar.gz"
echo "19314ceeb0f5028e11e43c31f6d79ca903d23a431ad824d0f4d9e7236a041fce  $bundle" | sha256sum -c -
tar -xzf "$bundle" -C "$GO2_STRIDE_CACHE_DIR"
ref="$GO2_STRIDE_CACHE_DIR/release-report"
(cd "$ref" && sha256sum --quiet -c checksums.sha256)
export UV_NO_SYNC=1
uv run --locked go2-demo --policy perceptive --smoke-steps 150
uv run --locked go2-demo --policy proprioceptive --smoke-steps 150
out="$GO2_STRIDE_CACHE_DIR/replay"
bash "$ref/scripts/replay.sh" "$out" "$GO2_STRIDE_CACHE_DIR/demo/checkpoints"
python3 "$ref/scripts/tables.py" "$out" > "$out/measurements.txt"
diff -u "$ref/measurements.txt" "$out/measurements.txt"
```

复跑命令固定具名预设，避免未来默认版本移动。脚本核验两份权重的完整摘要。只读结果可停在校验归档之后。每份策略目录含 `dev`、`held-out`、`extras` 和 `gait-history`。先看 `summary.json` 的分项原因，再对照各场景的 `velocity.csv`、`feet.csv` 与录像。归档省去重复的模型网格，运行时由项目重新生成场景。跨平台有差异时先比较具体失败项和时刻。

本次公开复核对应 [#678](https://github.com/Mtrya/go2-stride/issues/678)。[鲁棒性要求](https://github.com/Mtrya/go2-stride/issues/617)仍有缺口，[独立验收](https://github.com/Mtrya/go2-stride/issues/492)仍开放。自动回放也未覆盖现场手柄操作。
