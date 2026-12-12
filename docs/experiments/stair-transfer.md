# 120 mm 台阶前的停步发生在哪里？

[实验 #665](https://github.com/Mtrya/go2-stride/issues/665) 复核[从零训练 3200](perceptive-clean-hardening.md)。训练最后 400 次更新中，最高档台阶合计有 660 次成功，MuJoCo 等待后却在第一阶前停下。旧策略也有[确定性上楼失败](https://github.com/Mtrya/go2-stride/issues/482#issuecomment-7527577199)和[遮住台阶后改为撞阶](https://github.com/Mtrya/go2-stride/issues/483)的记录。这里固定权重与指令，分开上行和下行，先比较同一段路，再分开动作采样和高程噪声。

**3200 在训练引擎中试了六种上楼条件，均未登顶。** 等 0.60 s 再给 1.00 m/s 时，两边都在 x ≈ 0.28 m 停下。打开动作采样会碰到第一阶，仍然上不去。发布版 0400 能在两个引擎中登顶，但也有两种起步只在 Genesis 到达平台。

[两种起步的三路录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-stair-transfer.mp4) · [原始轨迹、权重与复跑脚本](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-stair-transfer.tar.gz) · [事先约定的对照和判据](https://github.com/Mtrya/go2-stride/issues/665)

## 怎样算到达

[Miki 等图 4](https://leggedrobotics.github.io/rl-perceptiveloco/assets/pdf/wild_anymal.pdf#page=3)在固定速度下区分接触前避开台阶与接触后未跨过，图 6 把地图扰动分组。这促使我们分开记录触阶和登顶，把高程扰动与 PPO 动作采样拆开。本项目使用自己的 PPO 与扫描扰动，不复刻论文的教师和学生训练。

- 采用[源码 b0c6fcf](https://github.com/Mtrya/go2-stride/commit/b0c6fcfecdb3946d5cc833a24447bfe2347bcefc)和原始接触设置。MuJoCo 开发地形种子 4919。核对训练台阶参数，首阶 x = 0.65 m，四级各高 120 mm、踏面长 240 mm。上行机身 x 到 1.81 m 算登顶，下行从 0.48 m 高平台出发，x 到 1.96 m 算走完。两边都取第一次结束，先跌倒或横向超过 ±1 m 判失败。登顶不代表通过原始 4.68 m 上下楼全程或满足追速、足端清阶要求。
- 名义增益与摩擦倍率 1，控制 50 Hz，目标机身高度 0.315 m。立即起步或先给 0.60 s 零指令，随后直行 8 s。只比较首回合，停用额外机动与停滞提前终止。Genesis 在环境自动重置前保存最后一步，记录末次物理解中机器人与楼梯的外部接触，每 20 ms 读一次。MuJoCo 每 2 ms 查积分后的几何接触。两者可能漏掉或计入不同的短时接触，不比较毫秒级先后。
- 3200 与发布版 0400 使用相同控制接口和 160 点高度网格。真实前视测各探针处的高度，填平用机身正下方的相对地高重复 160 次。均值动作是 `tanh(μ)`，采样是 `tanh(μ + σ ε)`，标准差取自冻结权重。扫描扰动使用训练末期设置，60% 名义、30% 整网格位置偏移、10% 大噪声。前两种逐点高程标准差 10 mm，偏移档每回合横纵位置标准差 80 mm，大噪声档逐点标准差 120 mm。
- Genesis 在 Colab T4 先做[资格复核](https://github.com/Mtrya/go2-stride/issues/665#issuecomment-7659752743)，再使用 768 个环境。每组固定选取上行、下行、平地各 64 个槽位，保留课程生成的物理地形，把台阶都设成最高档。每个速度与等待组合在四个采样条件中共用对应随机源，包括等待期间。补充 3200 填平与 0400 真实前视的均值动作。六种输入 × 六种起步 × 三种场地共 6,912 条首回合记录。固定输入的 64 份重复仅用于查一致性。MuJoCo 在 Linux CPU 复跑三个确定性条件共 54 条，五条与 #655 重合的机身、速度、足端 CSV 和首触一致。

## 上行和下行差多少

同一条件在两个引擎的初始 46 维本体和指令完全一致，160 点高度最大绝对差为 2.98×10⁻⁸ m，限幅后动作最大差为 1.94×10⁻⁷。这里比较的是同一权重、相同条件下的两份初始输入和输出。54 组确定性条件中，Genesis 各自 64 份状态轨迹逐项相同。下表每个引擎按六种不同指令和等待组合计数。

| 输入 | Genesis 上行触阶 | MuJoCo 上行触阶 | Genesis 登顶 | MuJoCo 登顶 | Genesis 下行完成 | MuJoCo 下行完成 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3200 真实前视 | 3 | 2 | 0 | 0 | 4 | 4 |
| 3200 填平 | 6 | 6 | 0 | 0 | 6 | 5 |
| 0400 真实前视 | 6 | 6 | 5 | 3 | 6 | 6 |

- 等 0.60 s 再给三挡（1.00 m/s）时，3200 上行在 Genesis / MuJoCo 的最大 x 为 0.279 / 0.281 m，两边都未触阶。相同等待和速度在平地最后一秒平均跑到 1.065 / 1.119 m/s，下楼也都走完。换成 0.45 m/s，下楼两种起步则都停在中途。平地也有速度差，等待后末秒为 0.329 / 0.447 m/s。
- 立即给三挡时，3200 两边触阶后都判跌倒。在 0.45 m/s 立即起步时仅 Genesis 检出触阶。1.20 m/s 立即起步时，Genesis 判跌倒，MuJoCo 在第一级附近未继续前进。两边早期的动作吻合不能保证碰撞后的结果相同。
- [三路录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-stair-transfer.mp4)左、中、右依次为 3200 真实、3200 填平和 0400 真实。第一段等待 0.60 s，右侧 0400 在 3.10 s 登顶。第二段立即起步，0400 停在上部踏面。0400 在 1.00 m/s 立即起步、1.20 m/s 等待后起步这两种条件只在 Genesis 登顶。两边均通过的三种条件是 0.45 m/s 的两次起步和 1.00 m/s 的等待起步。

![同一指令在两个引擎中的前进轨迹、动作与高程噪声配对结果](assets/stair-transfer.png)

## 采样增加了触阶，没增加登顶

每个速度和等待内配对 64 个槽位，按同槽位由失败变成功的数量减去反向变化。判据为主条件（1.00 m/s，等 0.60 s）下一个因素在另一因素两种设置的差值均同向达到 16/64，且另五种条件中至少两种达到同方向差值。分别对首次触阶和登顶检查。详见 `results/pairs.csv` 和 `results/decisions.json`。

- 动作采样对触阶满足判据。主条件下无论扫描是否加噪，都从 0/64 变成 64/64。等 0.60 s 再以 0.45 和 1.20 m/s 起步时，真值扫描下也各净增 64，带噪扫描下分别净增 63 和 62。立即起步的三组基线已全部触阶，采样不再有这么大的变化。
- 主条件下，采样动作配真实扫描的最大 x 中位数为 0.511 m，64 条全部耗尽时间。与扫描扰动叠加时为 0.513 m，4 条判跌倒、60 条耗尽时间。两组机身都没有达到第一阶立面所在的 0.65 m。前脚碰到台阶与身体越过台阶相差很远。
- 扫描噪声对触阶不满足判据。四种组合在六个条件上都没有一条上行登顶。下行时同时开两种噪声则有 368/384 完成。#655 汇总的 660 次成功有可能混入大量下行，不能由本轮倒推原训练的方向比例。原训练还有不同速度、随机摩擦与增益、变化中的权重、18 s 回合和机动指令。

### 为什么训练里没有记录停滞

这是看完轨迹后的补查。回放时关闭提前终止，再对耗尽时间的轨迹离线套用[训练时的连续低速条件](https://github.com/Mtrya/go2-stride/blob/b0c6fcfecdb3946d5cc833a24447bfe2347bcefc/src/go2_stride/genesis/env.py#L951-L960)。要求平面速度模长连续 125 步低于 0.08 m/s，且平面指令模长至少 0.30 m/s。三挡等 0.60 s 的同一条确定性真实前视轨迹会触发。动作采样下，真实扫描的 64 条和扰动扫描的 60 条耗时结束轨迹全部不触发，但末 2.5 s 的 x 净位移绝对值分别小于 44.9 mm 和 38.9 mm。见 `results/progress-windows.csv`。

采样时即时速度能反复越过阈值，净位移仍然很小。这提供了训练中可能漏报原地停滞的机制，不能证明原训练的每一回合都如此。旧策略[缩短窗口](stall-window-stage-c.md)和[仅对台阶奖励加进度条件](stairs-only-progress-gate.md)也没稳定登顶。

## 零指令时已经在向前动

这是[看到原始轨迹后追加的定位](https://github.com/Mtrya/go2-stride/issues/665#issuecomment-7659817605)，不参与上面的筛选。MuJoCo 从台阶前静止姿态释放。开始的 0.60 s 指令为零，3200 用真实前视时机身先前移 144 mm，填平时为 20 mm。0400 分别为 10 和 17 mm。延长到 8.60 s 全程零指令，3200 真前视最终在 x = 143 mm。它启动时向前挪了一段，之后稳定在附近。

为分开等待期和前进期，每组前 30 步用相同输入，第 31 步开始改前视。成对核对前 30 步的关节与基座状态、求解器热启动、观测、动作和实速逐项一致，第 31 步的 46 维本体和指令也一样。下表使用 3200 和 1.00 m/s。

| 等待期 | 前进期 | 最大 x | 首次触阶 | 结果 |
| --- | --- | ---: | --- | --- |
| 真实 | 真实 | 0.281 m | 无 | 未登顶 |
| 填平 | 真实 | 0.452 m | 无 | 未登顶 |
| 真实 | 填平 | 0.557 m | 1.112 s | 1.18 s 躯干接触 |
| 填平 | 填平 | 0.554 m | 1.242 s | 1.32 s 躯干接触 |

只改等待时的前视能改变停下的位置，三种速度均未恢复登顶。1.20 m/s 下它在 3.788 s 有过一次触阶。固定等待期状态、只改前进期前视，三挡切换第一步 12 关节的目标角变化 RMS 分别为 0.117 rad（真实等待）和 0.044 rad（填平等待）。前进时的预览独立影响动作，填平增加触阶却未带来登顶。

两份权重、两种等待期输入、三种非零速度组成的 12 条前进期填平回放，全都因为躯干接触终止。用每条末帧的完整位姿重建接触，都是躯干碰到第二级 `stride_step_1`。判为跌倒时姿态仍接近水平。0400 前进期看真实地形时，单改等待期已能让 1.00 m/s 从登顶变成未登顶，让 1.20 m/s 反向翻转。见 `switch/results.csv`、`switch/torso.csv` 和同名 NPZ。

## 对下一轮的影响

在这个权重、固定增益和三种指令下，单改等待或恢复训练期的动作采样都不能恢复上行。初始前视与动作在两引擎间非常接近，发布权重也能在相同输入下完成三挡登顶。优先检验[先学较矮台阶的无教师课程](https://github.com/Mtrya/go2-stride/issues/655#issuecomment-7658990350)。[Solo12 的工作](https://pmc.ncbi.nlm.nih.gov/articles/PMC10366154/)将代价、噪声和复杂地形分时引入，提示可以推迟部分难项，不能据此认定这里的主因。训练日志应把上行和下行分开，同时用确定性回放复核。保留 #617 的常规、起步、速度和站姿条件。本次没有改训练、默认权重或正式判据，没有打开预留集。

## 复跑

把两个归档解压到同一 `evidence` 下。`stair-transfer` 提供两份权重、源码、脚本、云端回放和本机结果。`clean-hardening` 用于复核重合的五条 MuJoCo 轨迹。文件摘要均为 SHA-256。

| 归档 | 摘要 |
| --- | --- |
| [go2-stair-transfer.tar.gz](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-stair-transfer.tar.gz) | `4872e1a008551d489df10e5bdb24c4e37d284f0e31c34acbf5bcfe809554ab49` |
| [go2-clean-hardening.tar.gz](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-clean-hardening.tar.gz) | `a62b8db28c9acd2413826176851cdeeeecf67bfa7c73efd8deadd5f91ffb19e1` |

`inputs/3200.pt` 来自 #655 的第 3,200 次快照，摘要 `1506b4b152481bf0f8396717416cc84e68e8a6fbc34ce7e2ad7f3799a049d0a5`。`inputs/0400.pt` 是发布前视权重，摘要 `c53474fdd13bc56afd36e20f6b30fe5ecad297211f38c44cbb17c449890634e2`。本机使用 Python 3.13.11、PyTorch 2.15.0、MuJoCo 4.1.0、NumPy 2.5.5、Pillow 13.0.0，另需项目固定的 Go2 模型、支持 EGL 的 Mesa、FFmpeg、ffprobe、fontconfig、Noto Sans CJK SC 和 `rsvg-convert`。在源码根目录执行，也可以用 `stair-transfer/inputs/source.tar.gz` 解压出的源码。

```sh
set -eu
uv sync --locked
uv pip install pillow==13.0.0
bash evidence/stair-transfer/scripts/reproduce.sh evidence replay
```

脚本在新目录重跑 MuJoCo 和时序切换，读取云端逐步数据重算配对、终止条件和图像，逐项对照归档。本次复跑的 168 份 CSV、59 份 JSON、15 张 PNG、440 帧录像和 86 份 NPZ 中的 290 个数组均与归档一致。二进制逐字节比较适用于相同运行环境。换平台若出现差异，先比较 `formal-check.json` 初始观测，再比 `results/runs.csv` 的首次触阶和终止位置。

另在 Colab T4、Python 3.13.18、PyTorch 2.15.0+cu132、Genesis World 1.5.0 上使用空白工作目录下的 `inputs` 重跑 Genesis。

```sh
cd evidence/stair-transfer/inputs
bash colab.sh qualify
bash colab.sh formal
```

资格批 195.1 s，正式批 809.0 s。正式批客户端连接中断一次，云端原进程完成 36 组，按远端 SHA-256 回收数据。`formal/info.json` 记录各组种子、起点、指令、位置偏移配置与脚本摘要。每组种子的计算方式是将指令速度在 `[1.00, 0.45, 1.20]` 里的零基索引乘 100，再加 665000 和等待步数。逐帧高度和动作随机源分别再加 10000 和 20000。`formal/*.npz` 以时间、场地、槽位、字段排列 `state`，每条只读 `lengths` 指定的前缀。`obs_mu_action` 保存各场地第一个槽位逐步的输入、动作均值和实际动作。`results/runs.csv` 按回合列出位置和终止，`results/summary.csv` 按条件汇总。重算各组配对时保留原来的槽位顺序。
