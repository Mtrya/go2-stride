# 先学 70 mm 台阶，切到全速后还能上楼吗？

**打底时学会了六种起步的矮阶上行，切换课程后，入选权重在同样六种起步下都没登顶。** [实验 #669](https://github.com/Mtrya/go2-stride/issues/669)沿用[直接训练 #655](perceptive-clean-hardening.md)的有效步数。分段候选最多保留 0400 已通过的 9/22 项，直接训练保留 11/22。两者都没走完三挡默认台阶。保留发布版 0400，未打开预留集。

[两种高度的同步录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-staged-climb.mp4) · [变速与停步三视角](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-staged-gait.mp4) · [打底 1000](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-staged-1000.pt) · [入选 1600](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-staged-1600.pt) · [轨迹、完整权重和复跑脚本](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-staged-hardening.tar.gz)

## 从矮阶到高阶

[原计划](https://github.com/Mtrya/go2-stride/issues/669)要求保留数超过 11，且三挡等 0.60 s 后走完 120 mm 台阶，才算改善了 #655 的主要问题。下面是[看到打底权重的开发结果后追加的定位](https://github.com/Mtrya/go2-stride/issues/669#issuecomment-7661288116)，不参与选权。复用[跨引擎对照](stair-transfer.md)的六种起步，MuJoCo 原始接触、开发种子 4919。纵向 0.45、1.00、1.20 m/s，各立即起步或先等 0.60 s。给前进指令 8 s，四级台阶首阶位于 x = 0.65 m，踏面长 0.24 m。先跌倒或横向超出 ±1 m 即失败。机身前进到 x = 1.81 m 算登顶。正式三挡还要下楼、走到 4.68 m 并过清阶检查。

| 冻结策略 | 每级 70 mm 登顶 | 每级 120 mm 登顶 |
| --- | ---: | ---: |
| 发布版 0400 | 6/6 | 3/6 |
| 直接训练 3200 | 3/6 | 0/6 |
| 打底 1000 | 6/6 | 0/6 |
| 分段入选 1600 | 0/6 | 0/6 |

![三挡等 0.60 秒后，打底与发布版均越过 70 mm 上行终点，入选权重停在平台边缘](assets/staged-hardening.png)

- [录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-staged-climb.mp4)左、中、右分别是 1000、1600 和发布版。等 0.60 s 再给三挡，1000 和 0400 分别在 2.78 s 和 2.76 s 到达矮阶平台。1600 前半程也往上爬，之后停在 x ≈ 1.65 m。图中时间含等待，足端色条显示最近一秒的接触，终止后保留最后一帧。
- 每级升至 120 mm 后，1000 六条都碰到台阶，五条跌倒、一条超时。录像第二段里 1000 的机身最远到 0.859 m，1600 到 0.590 m，分别在 1.86 和 1.52 s 因躯干接触终止。0400 在 3.10 s 登顶。
- 1600 的矮阶失败有三条到过 x = 1.66–1.69 m，另三条止于第一阶附近。为检查[接缝影响](https://github.com/Mtrya/go2-stride/pull/657)，追加两种几何。只合并最高踏面与平台仍为 0/6，再让下一级延伸到上一级下面，仅 1.20 m/s 立即起步恢复登顶。120 mm 两种几何都为 0/6。接缝能影响个例，无法解释全部失败。见 `height-pairs`、`height-joined` 和 `height-demo` 下的 `trials.csv` 及逐步轨迹。

## 上楼和下楼分别学到了什么

Genesis 训练用[方向分项](https://github.com/Mtrya/go2-stride/pull/668)，回合结束时按升降档前的级别累计。下表只取各阶段最高档，格内为区间新增成功数 / 失败数。同一环境会反复结束，这些数也受回合时长、课程升降和指令分配影响。训练动作有采样，不能把它们当成冻结权重的确定性通过率。

| 累计更新区间 | 每级高度 | 上行 | 下行 |
| --- | ---: | ---: | ---: |
| 601–800 | 70 mm | 287 / 258 | 614 / 0 |
| 801–1000 | 70 mm | 1073 / 234 | 642 / 0 |
| 1001–1200 | 120 mm | 0 / 714 | 299 / 7 |
| 1001–1600，含上一行 | 120 mm | 1 / 1810 | 1045 / 21 |
| 2801–3200 | 120 mm | 0 / 657 | 677 / 4 |

后段共有 79 个台阶环境。39 个从头固定在最高档上行，另 30 个上行和 10 个下行按结果升降。全部 2,200 次更新中，120 mm 上行成功 5 次、失败 4,876 次。下行成功 3,859 次、失败 61 次。末 400 次若只看总计，会得到 677 次成功，全部来自下行。这不能倒推 #655 的历史数据。

后段 70、95、120 mm 上行累计成功占比分别为 1170/1917、136/1291 和 5/4881。70 mm 还有训练成功，六个冻结起步全失败也不能说明它已失去所有矮阶能力。详见 `training-windows.csv` 和 `colab/formal/full/verification.json`。

## 候选如何选出

[开跑前锁定](https://github.com/Mtrya/go2-stride/issues/669#issuecomment-7660499284)四个候选。后段本地编号 0600、1000、1400、2200 对应下表的累计更新。先比较 0400 已通过的 20 项常规和下楼、冲刺停步两项补充的保留数，再看三挡默认、常规通过数、两种站姿中较差的相对角差和较晚更新。开发集和三挡均使用原始接触设置。两份对照的 194 份轨迹 CSV、8 份汇总以及五档 40 条速度轨迹摘要与之前结果相同。

| 权重 | 保留 / 22 | 开发 / 21 | 三挡默认 / 4 | 站立与再起立前后小腿角差（rad） | 极端响应 |
| --- | ---: | ---: | ---: | ---: | --- |
| 0400 | 22 | 20 | 2 | 0.729 / 0.796 | 未过 |
| 直接训练 3200 | 11 | 10 | 1 | 0.034 / 0.009 | 通过 |
| 打底 1000，仅诊断 | 1 | 1 | 0 | 0.137 / 0.132 | 未过 |
| **分段 1600** | **9** | **8** | **0** | **0.059 / 0.030** | 未过 |
| 分段 2000 | 8 | 7 | 0 | 0.065 / 0.049 | 未过 |
| 分段 2400 | 6 | 5 | 0 | 0.055 / 0.058 | 通过 |
| 分段 3200 | 5 | 5 | 0 | 0.050 / 0.056 | 未过 |

1600 保住了补充下楼，常规直穿新增两处跌倒，发生在台阶和离散障碍。四地形三挡等待 0、0.60、2、3 s，仅等 3 s 的连续起伏走完。固定等待 0.60 s，0.75、0.90、1.00、1.10、1.20 m/s 中，仅连续起伏 0.90 m/s 通过。极端用例在 2.52 s 跌倒，没有进入持续满杆段，平地配对响应也未满足方向要求，不能据此判断满杆后会发生什么。

[#617](https://github.com/Mtrya/go2-stride/issues/617)要求保留至少 20/22、常规无新增跌倒、默认 4/4、四种起步至少 14/16、五档至少 17/20、站立与再起立末秒四足全程接触且两种角差各缩小至少 25%、极端响应通过。1600 只满足其中的站姿与支撑要求。详见 `evaluation/selection.json`。

## 站稳和走得自然是两件事

- 1600 在平地零速度下，站高指令依次为 0.315、0.20、0.315 m，每段 3 s。末秒实高为 0.304、0.213、0.300 m，四足全程接触。前后腿小腿角分别先按左右取均值，再求前后差的绝对值。站立和再起立相对 0400 各缩小 92% 和 96%。行走中的低姿态追速仍未过。
- [变速录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-staged-gait.mp4)每两秒切一次指令。0.9 m/s 时两前足几乎同时落地，两后足也一起落地，和目标对角小跑不符。检查 `evaluation/*/extras/summary.json` 的 `sprint-stop`，0.9 m/s 段后半程两组对角支撑占比在打底 1000 和四个候选中均为 0。对照 0400 为 34% 和 38%，直接训练 3200 各 36%。这一差异在切入高阶前已存在。五个移动段的后半程，两组对角支撑占比都为零。2.8 m/s 时后半程平均实速 2.803 m/s、腾空占 34%，速度达到了，支撑滑移的 95 分位仍有 0.804 m/s。最后停步恢复四足接触。
- 另按 [#648](https://github.com/Mtrya/go2-stride/issues/648) 分开平地从静止和三挡减速到一挡。给 0.35 m/s 维持 4 s，末两秒实速为 0.405 和 0.404 m/s。按 20 ms 记录，离地至少 60 ms 再落地的完整摆动两组都是零。按 2 ms 物理解积分接触点切向速率，法向力大于 10 N 的左、右前足累计滑移分别为 265 / 270 mm 和 276 / 277 mm。从静止起步时，前足最长连续卸载均为 32 ms，后足均为 40 ms。见 `entry/response.csv`、`entry/slip.csv` 和各自的 `solved.npz`。

## 能排除什么

单次同预算比较没有支持[先易后难的这一种安排](https://github.com/Mtrya/go2-stride/issues/655#issuecomment-7658990350)。起初能上矮阶，不能保证一并增加速度范围、扫描噪声、增益变化、机动与固定最高档后还能保住它。仅凭这次联合切换，无法给任何一项分配单独的因果责任。

[LP-ACRL 的对照](https://arxiv.org/html/2601.17428v1)提示，长期把样本分给几乎必败的任务，可能挤占仍有进展的中等难度。论文在 ANYmal 上还区分上下楼等不同任务。这里 39 个环境全程固定在几乎无成功的高度，而 70 到 95 mm 之间没有训练档。后续高阶课程值得检验减小这个高度跨度，让已有上行能力决定高阶暴露，并在相同速度和起步下跟踪矮阶是否保留。

在投入下一轮全速训练前，先检查能否在打底时同时保住对角小跑和矮阶上行。直接训练与打底使用相同的动作缩放，初始标准差分别为 0.50 和 0.30。只改变这一项即可检验探索幅度对本次打底结果的影响。

## 训练和复跑

[打底配方](../../configs/perceptive-staged-foundation.toml)和[全速配方](../../configs/perceptive-staged-full.toml)使用[同一提交](https://github.com/Mtrya/go2-stride/commit/7fd8f391921077d5a2b3106fc74ee929c1b8387f)。两段都用 seed 1，1,024 环境 × 24 步，共 78,643,200 条有效转移。每 200 次保存。160 点前视 CNN、动作缩放 0.85 rad、八档穿越、多布局和高度绝对误差沿用 #655。没有教师、冻结归一化或触地附加代价。0400 和 #655 的权重仅作验收对照。

- [Margolis 等图 3](https://leggedrobots.org/lrws_2022/assets/pdfs/paper24.pdf#page=3)比较从窄指令扩展和直接覆盖宽范围，促使我们先收窄平地多轴指令。[Solo12 课程对照](https://pmc.ncbi.nlm.nih.gov/articles/PMC10366154/)把噪声、代价和难地形分开引入。这里采用预定切换点，前 1,000 次从随机参数开始，初始动作标准差 0.30，平地纵向 −0.6 至 1.2 m/s，台阶 15–70 mm，名义增益和摩擦，无扫描噪声、机动和名义站姿正则。
- 后 2,200 次从 1000 初始化，平地纵向扩到 −1 至 2.8 m/s，最高台阶和障碍升至 120、130 mm，恢复扫描扰动、机动、独立 Kp/Kd ±10%、摩擦倍率 0.75–1.25 和名义站姿权重 0.30。完整载入网络、已学动作标准差与归一化，重建优化器和环境课程。含镜像样本，Actor 和 Critic 各自从 49,152,000 计到 157,286,400。
- Colab T4，Python 3.13.18、PyTorch 2.15.0+cu132、Genesis World 1.5.0。先以 416 环境单独做 32 + 16 次资格检查，再从零正式训练。有效两段训练循环各 2,621.0 和 5,977.0 秒。第一个实例在后段被回收，丢失的更新次数未知。第二台 T4 从原定切换点重跑整个后段，初始权重摘要、兼容性检查和有效配置逐字节相符。未合并丢失进程的任何分数或样本，实际消耗高于有效步数。[中断记录](https://github.com/Mtrya/go2-stride/issues/669#issuecomment-7661613897)。
- [完整归档](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-staged-hardening.tar.gz)的 SHA-256 为 `2dd412f34835dafdf9b930b895f41ce268cab702a27156963a102c0f633c085b`。打底权重为 `a7a52139cfb0a59def5fdc9d4a1b34bf6adb502e42a7ffe1617be1762123d10c`，入选权重为 `0633fbb1d7a76de55a7d66ef69d18c261659067301fe79292b9876593d448e10`。完整日志、硬件与每份权重摘要在 `colab/formal`。同一快照的编号分别按段内更新和累计更新命名，1600 对应 `colab/formal/full/policy-0600.pt`。

验收使用 Linux CPU、Python 3.13.11、PyTorch 2.15.0、MuJoCo 4.1.0、NumPy 2.5.5、Pillow 13.0.0、Mesa EGL、FFmpeg、ffprobe、fontconfig、Noto Sans CJK SC、DejaVu Sans 和项目固定的 Go2 模型。归档省略重复的网格文件，复跑时重新建场。

```sh
set -eu
tar -xzf go2-staged-hardening.tar.gz
mkdir source
tar -xzf staged-hardening/eval-source.tar.gz -C source
cd source
uv sync --locked
uv pip install pillow==13.0.0
bash ../staged-hardening/scripts/reproduce.sh ../staged-hardening ../replay
```

从归档源码重跑，1,175 份 CSV、63 张 PNG 和 3 段 MP4 逐字节一致，657 份 JSON 解析结果及 12 份 NPZ 中的 72 个数组分别相同。逐字节比对适用于相同运行环境，跨平台应先核对 `evaluation/selection.json` 的权重和每项判据，再对照首次触阶与速度轨迹。

另在 Colab 从头训练时，在包含归档的空目录中执行下列命令。只重跑后段可把 `colab/full-input.tar.gz` 解压到空目录，进入该目录执行 `bash resume-full.sh`。这一步保留归档中的打底权重。

```sh
set -eu
tar -xzf go2-staged-hardening.tar.gz
mkdir training
cp staged-hardening/colab/{source.tar.gz,source-revision.txt,inputs.sha256,run-staged.sh} training/
cd training
bash run-staged.sh qualify
bash run-staged.sh formal
```
