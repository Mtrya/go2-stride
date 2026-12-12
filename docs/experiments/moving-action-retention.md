# 约束运动时的动作偏移，能否保住通过路线和站姿收益？

**保留发布 0400。** 新约束将同帧关节目标偏差降了约四分之三。选中的 700 保住 19/22 项，比无约束 800 多三项。三挡起步 12/16，但四次碎块均卡住。站立和再起立的小腿角差分别减小 21.4% 和 20.5%，均未达到 25%。

## 问题与判据

[宽速域组合训练](perceptive-terrain-hardening.md)让三挡巡航从 8/16 增至 13/16，代价是丢掉 6 条原先通过的路线。Actor 输入统计已冻结。[这次试验](https://github.com/Mtrya/go2-stride/issues/637)检验同一训练分布上，直接约束运动时的动作偏移，能否同时保留旧路线、巡航和站姿收益。

沿用[选取规则](https://github.com/Mtrya/go2-stride/issues/617#issuecomment-7648827579)。第 600、700、800 次更新中，先比较保住的原开发 20 项及逐级下台阶、冲刺停步 2 项。如果相同，依次看等待 0.60 s 的三挡巡航通过数、开发总通过数、站立和再起立中较差的前后小腿角差相对值，最后优先较晚的快照。三挡指 1.00 m/s，分别跑台阶、障碍、连续起伏和碎块。选取后才加测等待 0、2、3 s，合计 16 条。四次起步共享场景，不能当作独立随机样本。

[开跑前](https://github.com/Mtrya/go2-stride/issues/637)区分了两种判断。

- 继续研究这项约束，要求至少保住 18/22，三挡至少 3/4，四种起步至少 12/16。名义站立与再起立各自末秒须全程四足着地，前后小腿平均角差比发布版各减小至少 25%。
- 进入预留复核还要求保住 22/22 且三挡 4/4。发布需进一步满足[主任务](https://github.com/Mtrya/go2-stride/issues/617)的预留、步态与跨机条件。极端指令、动作偏差、起步配对和键盘回放单列。

## 运行配置

以[发布归档](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-570-local-rerun.tar.gz)中的 `go2-570-local-rerun/570-rerun/full/policy-0400.pt` 为起点，SHA-256 为 `c53474fdd13bc56afd36e20f6b30fe5ecad297211f38c44cbb17c449890634e2`。对照为[同预算无约束训练](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-terrain-hardening.tar.gz)及其选出的 800。本轮使用[训练代码](https://github.com/Mtrya/go2-stride/commit/fd369573b2ec1b8e0c18e323fe478fca7507c322)与[同一配置](../../configs/perceptive-terrain-hardening.toml)，仅增加 `--moving-reference-weight 8`。

[Schmitt 等的式 (2)](https://arxiv.org/pdf/1803.03835)让教师在学生实际访问的状态上给出参考。[四足多任务训练的式 (2) 与第三节](https://arxiv.org/pdf/2610.10601)按指令选取有教师的任务，单独约束动作均值，把探索尺度留给强化学习。这里冻结起始策略和输入统计，用学生在 Genesis 采到的同帧观测计算教师动作。三轴指令中至少一轴非零时，对两者的 12 维均值分别取 tanh，再计算动作均方误差。对选中样本求平均，乘 8 加入 PPO 损失。PPO 同时使用原始样本与镜像样本，模仿损失只用原始样本。零指令不受这项约束。系数取自[早期离线实验](genesis-stop-anchor.md)中 8 和 32 的较弱一档，两种采样的损失量级不能直接等同。推理仅用学生。

Colab Tesla T4 上使用 Python 3.13.18、Genesis 1.5.0、PyTorch 2.15.0+cu132。训练 `rough-development` 五档难度，四类直行各八档速度，最高 1.20 m/s。各难度四个碎块、三个障碍布局，Kp 与 Kd 各独立变化 ±10%，保留名义站姿代价 0.30。冻结 Actor 输入统计，Critic 继续更新，Actor 学习率上限 0.00003。资格检查用 416 环境 × 24 步 × 32 次。正式从原 0400 重新启动，seed 1，1024 环境 × 24 步 × 800 次。

验收为同一台 Linux x86-64 CPU，Python 3.13.11、MuJoCo 4.1.0、同版 PyTorch，两条 Torch 线程，Mesa 软件渲染。控制周期 20 ms，物理步长 2 ms，Kp=40、Kd=1，开发地形种子 4919。未调整场景、控制或正式判据。

## 结果

资格检查用时 56.97 s。正式训练用时 2,193.69 s，19,660,800 个环境步中，16,359,879 步施加动作约束，3,300,921 步零指令全部排除。每次更新核对了这两组之和与原始采样量。名义站姿代价触发 2,023,835 步。三个候选的 Actor 统计与起点逐张量一致，计数保持 388,300,800，末次 Critic 计数为 427,622,400。

两轮训练去掉新增的权重字段后，实际配置完全相同，包括 Genesis 读回的 1,024 对增益。正式训练首次更新之前的指令计数、跟踪误差、平均回报、站姿触发数、跌倒数及地形统计均一致。之后各自闭环采样。两轮各只有一个训练种子。

| 训练最高难度 | 台阶 | 障碍 | 连续起伏 | 碎块 |
| --- | ---: | ---: | ---: | ---: |
| 无约束通过 / 失败 | 9,135 / 158 | 6,869 / 633 | 6,108 / 0 | 5,871 / 57 |
| 有约束通过 / 失败 | 8,955 / 265 | 6,273 / 931 | 6,072 / 0 | 5,838 / 56 |

四类地形的八个速度档都有直行采样，最少的一档为 137,273 步。表中是训练课程事件，分母随到达各档的次数变化。训练中碎块失败较少，并未保证迁移后的巡航。

### 动作偏移与闭环结果

按[同帧对照](https://github.com/Mtrya/go2-stride/issues/637#issuecomment-7649707520)，复用发布策略在[九条开发路线](short-continuation-retention.md)上的观测，先逐帧核对原关节目标。取 3,900 个运动帧，在相同观测上独立计算各快照的确定性目标。对每条路线的所有运动帧与 12 个关节取偏差均方根，再取九条路线的中位数。训练未使用这些 MuJoCo 观测。下表箭头左边为无约束对照，右边为本轮结果。

| 更新 | 同帧偏差（毫弧度） | 保留 / 22 | 开发 / 21 | 补充 / 2 | 三挡 / 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 发布 0400 | 0 | 22 | 20 | 2 | 2 |
| 600 | 65.9 → 17.6 | 15 → 19 | 14 → 17 | 1 → 2 | 4 → 3 |
| 700 | 67.0 → 17.6 | 14 → **19** | 13 → **18** | 1 → 1 | 2 → 3 |
| 800 | 65.8 → 17.1 | 16 → 17 | 15 → 16 | 1 → 1 | 4 → 3 |

三个时点的九条路线偏差都下降了。800 的中位数最小，保留数反而是有约束组中最低的。600 和 700 保留数、三挡成绩打平，700 因开发通过数更高入选。其 SHA-256 为 `dc5478eead17bf73a60c50036f3e1588e9e483211e14458a951af0ffe87027b4`。无候选满足预留复核条件，本轮没有运行预留集。

600 恢复了上轮选中权重失去的高速冲坡和下台阶。常规台阶走完了，但左斜行的横向速度指令为 +0.10 m/s，评分窗均值 −0.060 m/s，RMSE 0.166 m/s 超过 0.13 m/s。碎块变指令未到终点，0.90 和 1.00 m/s 碎块直行最远分别到 x=2.02、1.39 m。

700 恢复碎块变指令和 0.90 m/s 全部直行，1.00 m/s 碎块最远仍只到 x=2.07 m。台阶上停步的四足同时接触率从 600 的 100% 降至 6%。高速冲坡已经越过终点，但 2.62 s 摔倒。下台阶未摔倒且完成路线，0.34 m/s 段的纵向速度 RMSE 为 0.300 m/s，超过 0.15 m/s。两份候选均走过离散障碍，但没能在障碍中途停稳。

800 恢复高速冲坡，失去前推恢复、台阶、碎块、直行组与补充下台阶，原障碍停步仍未解决。三个时点均通过冲刺停步。三份快照各有得失，不能合并计分。

### 巡航与接触

| 等待 0、0.60、2、3 s 后的三挡直行 | 台阶 | 障碍 | 连续起伏 | 碎块 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 发布 0400 | 2 | 3 | 3 | 0 | 8/16 |
| 无约束 800 | 4 | 3 | 3 | 3 | 13/16 |
| 有约束 700 | 4 | 4 | 4 | 0 | 12/16 |

700 四次碎块最远分别到 x=1.39、2.07、1.49、1.23 m，终点为 3.20 m。以[同足相反法向的判据](rubble-drive.md#补查接触方向)复核 15 条使用高度场的开发和起步轨迹，7,735 个控制步的机身位置、姿态、末子步力矩逐值吻合。四条失败均在左后足检出该组合，首次出现分别在 1.558、2.938、3.658、4.398 s，末秒 50 帧均持续。其余 11 条全程未检出。等待 0.60 s 的首个异常处，半径 22 mm 的足端球心低于局部表面 8.52 mm，球心投影和圆周 16 点等高。这与[接触模型讨论](https://github.com/Mtrya/go2-stride/issues/639)中的深陷现象一致。仍不能只靠这一对应关系判定原因。

### 起步姿态能解释哪些变化

[补充对照](https://github.com/Mtrya/go2-stride/issues/637#issuecomment-7649961954)只用于诊断。对开发中以等待起步的冲坡、下台阶和两档速度四类直行，各用发布版与候选完成初始零指令段。保留仿真状态、指令接口与上一步动作，从第一条运动指令起由另一个策略完成余下整条路线，包括最后停步。等待段机身、足端、速度 CSV 逐行核对原单策略轨迹。这里的差异包含姿态、速度、历史动作和接触状态，不能只归因于小腿角度。正式分数一律来自同一策略跑完全程。

上轮无约束 800 用发布版的等待段出发，高速冲坡仍在 x=4.43 m 附近摔倒，下台阶仍只到 x=1.25 m。反向配对均通过。0.90 m/s 连续起伏从卡滞恢复通过，1.00 m/s 连续起伏则由通过变为卡滞。相同站姿对不同速度的影响方向可以相反。

本轮 700 高速冲坡换回发布版起步后通过，反向配对也通过。下台阶两种混合配对都能到终点，但都没能恢复速度跟踪。0.90 m/s 四条直行在两种起步与两种运动策略的组合中全部通过。1.00 m/s 碎块四种组合全部卡滞。仅恢复起步状态对这些失败没有统一效果。

### 站姿与变速

名义站立、蹲下、再起立各 3 s，目标为 0.315、0.20、0.315 m，各取末秒 50 帧。前后角差为左右小腿关节角的前腿均值与后腿均值之差的绝对值。俯仰另取固定开发站立第 2 s 末帧。

| 权重 | 站 / 蹲 / 再起立均高（mm） | 站 / 再起立前后角差（rad） | 俯仰 |
| --- | ---: | ---: | ---: |
| 发布 0400 | 301 / 206 / 304 | 0.729 / 0.796 | −16.1° |
| 无约束 800 | 299 / 205 / 300 | 0.259 / 0.289 | −5.6° |
| 有约束 600 | 299 / 206 / 302 | 0.535 / 0.610 | −11.7° |
| 有约束 700 | 300 / 205 / 303 | 0.573 / 0.633 | −12.6° |
| 有约束 800 | 298 / 208 / 300 | 0.638 / 0.707 | −14.2° |

五份权重三个静态测量窗均为四足全程接触。700 在固定站立评分窗内没有抬足，机身水平速度 RMS 4.4 mm/s。与发布版相比，前小腿均角从 −1.254 变为 −1.350 rad，后小腿从 −1.983 变为 −1.923 rad。图中躯干仍明显前高后低。三个时点中，600 的角差最小，但再起立仅缩小 23.4%。

![相同键盘指令第 2 秒，左为发布版，中为无约束 800，右为有约束 700](assets/moving-action-retention/stand.png)

[有约束 700 三视角变速录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-moving-reference-0700-gait.mp4)在 3.56 s 由左前、右后支撑，3.68 s 切换到右前、左后。对角足的接触条交替清楚。取 0.40、0.90、1.50、2.00、2.80 m/s 各段末秒，实际均速为 0.390、0.853、1.464、1.984、2.800 m/s。恰好一对对角足接触的比例为 34%、64%、80%、82%、62%。仅最高速出现四足腾空，占 10%，例如 9.32 s 的一帧。慢走摆动足最高净空只有 13.0 mm，脚仍贴近地面。

极端指令另看。700 在开发地形进入 (2.0, 0.5, 1.5) 的三轴大杆量后执行 75 步，头十步与同前缀归零分支的力矩差 RMS 为 11.82 N·m，4.10 s 摔倒。平地配对头 0.60 s 的横向速度均值差为 0.004 m/s，低于 0.065 m/s 门槛，未通过方向响应检查。600 与 800 通过响应检查，随后也在极端地形摔倒。

### 实际键盘指令

在独立 Xvfb 显示上，用 XTest 向 `go2-demo --record` 的真实窗口发送按键。默认入口在线解析到发布 0400。先静止、按 C、保持 C 用一挡前进、松 C、换三挡、用 Shift 加三轴、保持前进并按空格制动。R 重置后再以四挡前进、满三轴和松键停步。共 679 和 295 个控制步。官方 `--replay` 逐步重现机身位置与三轴速度。保存前将场景绝对路径改为相对标识，复跑的四个 CSV 字节相同。附加运动测量后，足端文件多出离地间隙的数值，原有 3,896 行足端坐标与接触状态逐值一致。下表在相同指令时刻分别闭环重放三个策略，取各段后半程。

| 权重 | 按 C 静止均高（mm） | 按 C 一挡均高（mm） | 按 C / 松 C 一挡均速（m/s） | 按 C 一挡四足接触帧 / 51 |
| --- | ---: | ---: | ---: | ---: |
| 发布 0400 | 193 | 206 | 0.223 / 0.347 | 46 |
| 无约束 800 | 193 | 207 | 0.216 / 0.314 | 19 |
| 有约束 700 | 193 | 206 | 0.210 / 0.340 | 26 |

[三份权重同步回放](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-moving-reference-keyboard.mp4)包含 350 帧，逐帧核对了三份策略各自的机身位置、速度、足端位置和接触。

![一挡保持 C 前进，第 5.26 秒及此前一秒的接触时序](assets/moving-action-retention/low-walk.png)

正式验收的低姿走设为 0.22 m、0.40 m/s，而 C 加一挡实际请求 0.16 m、0.35 m/s。发布 0400 在后者的 51 帧里有 46 帧四足同时接触，204 个足端样本中只有 5 个高于地面，最大净空 0.73 mm。对相同速度松开 C 后，四足同时着地降至 20 帧。前者能向前移动，低姿迈步仍很贴地。

为区分脚的滚动与滑动，在每个控制步末子步读取[接触力和足端刚体速度](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-objectvelocity)，将球心速度加上角速度与接触点偏移的叉积，投影到接触坐标系，与解算器 `efc_vel` 的三分量核对，绝对误差不超过 1e−10。按[积分顺序](https://mujoco.readthedocs.io/en/stable/programming/simulation.html#simulation-loop)取样比上面的积分后足端位置早 2 ms。上述低姿窗口中，正法向力的 204 个接触里有 98 个切向速率超过 0.1 m/s，法向力中位数 3.14 N，其余 106 个中位数 61.35 N。前一组仅占法向力总和的 9.0%。较快的相对滑动多发生在轻载脚上。这里按 50 Hz 抽样，没有把所有擦地都算作承重滑移。

重置后的平地四挡先直行 0.64 s，再将 (2.8, 0.5, 1.5) 保持 1.54 s。700 后半段实测均值为 (2.603, 0.272, 1.355)，发布版为 (2.498, 0.186, 1.265)。三份策略两段均未摔倒。这次的前缀、纵向幅度和统计窗都不同于正式极端判据。键盘回放不能代替实体手柄演示。

## 结论

在这一种子和同机复核中，运动模仿确实减少了固定观测下的动作偏移，也保留了更多原路线。但三挡碎块与站姿收益弱于无约束对照，未达到继续投入同一配方的条件。前视策略的正式入口继续使用发布 0400，本轮不改固定预设。

700 的高速冲坡在保留相同运动策略、换回发布版等待段后恢复，说明出发状态也能改变通过性。原权重和 700 在同一碎块三挡场景的两种起步状态下都未通过，异常接触也在两轮训练和发布版中反复出现。下一步优先复核[高度场卡足](https://github.com/Mtrya/go2-stride/issues/639)对通过性判断的影响，正式模型和分数保持不变。台阶停步、斜行跟踪和冲坡出口的损失没有这项解释，仍需分开处理。

## 复跑

从[实验归档](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-moving-reference.tar.gz)取 `moving-reference`，从[无约束对照](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-terrain-hardening.tar.gz)取 `terrain-hardening`，从[同帧观测](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-short-continuation-retention.tar.gz)取 `actor-retention`，均解压到 `evidence`。实验归档的 SHA-256 为 `3f76223161f3fc323c3cbb66e78f0b1675bdd4a40adccb013c07e2940fe98c4d`。两个对照的校验值分别见[组合训练](perceptive-terrain-hardening.md#复跑)和[动作分解](short-continuation-retention.md#方法与复跑)。`keyboard/policy.pt` 是演示入口取得的发布 0400，训练和复跑共用这份起点。

在上述代码提交的仓库根目录执行。训练仅在 Colab GPU 上运行。归档的 `colab` 目录包含当时的代码压缩包、安装与启动脚本、日志、实际参数和快照。

```sh
set -eu
fixture=evidence/moving-reference
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
uv sync --locked --extra genesis
for run in qualify formal; do
    set --
    if [ "$run" = qualify ]; then set -- --num-envs 416 --iterations 32; fi
    uv run --locked --extra genesis python -m go2_stride.genesis.train --device cuda --init-policy "$fixture/keyboard/policy.pt" --config configs/perceptive-terrain-hardening.toml --moving-reference-weight 8 --output "$run" "$@"
    uv run --locked --extra genesis python "$fixture/colab/verify-training.py" "$run" "$fixture/keyboard/policy.pt"
done
```

CPU 验收从已发布的三份候选开始。需要能获取固定版本的官方 Go2 模型，并安装 FFmpeg、ffprobe、DejaVu Sans 和支持 EGL 的 Mesa。使用新输出目录。复用原发布策略的开发评分和 CSV 作对照，`paired.sh` 同时复跑两次训练的配对诊断。键盘按压的实际时长受窗口调度影响，精确复跑使用归档指令。

```sh
set -eu
fixture=evidence/moving-reference
scripts=$fixture/scripts
old=evidence/terrain-hardening
weights=$fixture/colab/hardening-formal
uv sync --locked
uv pip install pillow==13.0.0
export UV_NO_SYNC=1 PYTHONPATH=src:. CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir replay
ln -s "$(realpath "$old/evaluation/published")" replay/published
for k in 0600 0700 0800; do
    bash "$scripts/evaluate.sh" "$weights/policy-$k.pt" "replay/$k" development
done
pick=$(uv run --locked python "$scripts/select_candidate.py" replay)
bash "$scripts/evaluate.sh" "$weights/policy-$pick.pt" "replay/$pick" final
uv run --locked python "$scripts/readout.py" replay
bash "$scripts/paired.sh" "$old" evidence/actor-retention replay paired
```
