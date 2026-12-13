# 两轮续训后，哪份权重适合默认演示？

**保留 0400。** [#676](https://github.com/Mtrya/go2-stride/issues/676) 的最终训练候选 [7200](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-final-7200.pt) 能在 120 mm 台阶上连续上下楼，站姿也更对称。但它在开发集前推时新增跌倒，预留集从 0400 的 17/21 降至 15/21。演示接触设置下的五档直行达到 19/20，仍会在操作者常用的三挡偏出离散障碍路线。两轮训练到此结束，权重单独提供，保留[当前发布入口](https://github.com/Mtrya/go2-stride/releases/tag/go2-570-local-rerun)。

| 轮次 | 训练配置 | 权重 | 三视角变速和停步 | 台阶对照 | 含源码、权重、日志、轨迹及录像的复现包 |
| --- | --- | --- | --- | --- | --- |
| 第一轮 | [自动障碍课程与较低加速度惩罚](../../configs/perceptive-final-continuation.toml) | [5600](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-final-5600.pt) | [步态](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-final-5600-gait.mp4) | [3200、5600、0400](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-final-5600-stairs.mp4) | [final-continuation](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-final-continuation.tar.gz) |
| 第二轮 | [每级八种碎块布局](../../configs/perceptive-final-layouts.toml) | [7200](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-final-7200.pt) | [步态](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-final-7200-gait.mp4) | [5600、7200、0400](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-final-7200-stairs.mp4) | [final-layouts](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-final-layouts.tar.gz) |

![起步前等待 0.60 秒，随后给 1 m/s。第 5.98 秒，左侧 3200 向前翻，中间 5600 和右侧 0400 正在走完下楼段。](assets/final-continuation.png)

## 如何选择

起点 [3200](automatic-stairs.md) 在六种起步中五次登上 120 mm 平台，却在默认三挡下楼时前翻。[第一轮](https://github.com/Mtrya/go2-stride/issues/676#issuecomment-7666730562)把离散障碍最高难度固定比例从 0.50 降到 0，加速度惩罚 `dof_acc` 从 0.05 降到 0.01。训练时长和两个参数同时改变，无法拆分各自贡献。

第一轮入选的 5600 在原始场景仍丢掉五项，其中碎块常规、前推和综合直穿涉及碎块。结合[布局敏感性](rubble-layout-sensitivity.md)和 [Rudin 等 §3.1](https://proceedings.mlr.press/v164/rudin22a/rudin22a.pdf#page=4) 对地形种类与难度的区分，[第二轮](https://github.com/Mtrya/go2-stride/issues/676#issuecomment-7668329774)保持高度和速度范围，只将每个难度的碎块布局从 4 种扩到 8 种。没有同长度四布局续训对照。新增保留项来自台阶，上述三项均未恢复。

原始 MuJoCo 中，0400 已通过的 20 项常规开发用例和下楼、冲刺后停步组成 22 项保留集。每轮从第 800 次更新开始，每 400 次取一份。依次比较保留数、默认三挡通过数、常规通过数、站立和再起立中较差的相对腿角差（越小越好），仍同分取较晚者。下表各列按累计轮次一一对应，详见两包的 `evaluation/selection.json`。

| 累计轮次 | 保留 /22 | 三挡 /4 | 常规 /21 |
| --- | --- | --- | --- |
| 4000、4400、4800、5200、**5600** | 16、13、16、16、**17** | 1、3、3、2、**3** | 14、11、14、15、**15** |
| 6400、6800、**7200**、7600、8000 | 17、17、**18**、18、16 | 1、1、**2**、1、3 | 15、15、**16**、16、14 |

7200 与 7600 同为 18/22，三挡多过一项。[冻结选择](https://github.com/Mtrya/go2-stride/issues/676#issuecomment-7670094230)后，为回答最终发布问题，只对 7200 和 0400 复跑完整预留集，不再选模。两者都未通过台阶、障碍、碎块和综合直穿，7200 还丢掉前推与坡面冲刺直穿。既有预留场景曾用于历史版本验收，分数仅描述这组固定测试。

## 同一权重换接触设置，结果会变多少？

用 `go2-demo --replay` 重放直行指令，对比 `--original-contacts` 和[演示默认接触](https://github.com/Mtrya/go2-stride/pull/657)。各列统计台阶、离散障碍、连续起伏、碎块四地形上的通过数。默认三挡等 0.60 s 后给 1.00 m/s。四种起步改等待为 0、0.60、2、3 s。五档保持等待 0.60 s，改速度为 0.75、0.90、1.00、1.10、1.20 m/s。三组共享默认三挡，不能相加。要求不跌倒、出界前走完路线，并在有清障要求时四足越过障碍。

| 权重 | 原始三挡 /4 | 起步 /16 | 五档 /20 | 演示三挡 /4 | 起步 /16 | 五档 /20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0400 | 2 | 8 | 12 | 3 | 15 | 18 |
| 3200 | 1 | 3 | 9 | 4 | 13 | 16 |
| 5600 | 3 | 11 | 14 | 4 | 16 | 17 |
| 7200 | 2 | 9 | 13 | 3 | 13 | 19 |

7200 演示五档唯一失败是默认三挡离散障碍。2.76 s 时已在 x ≈ 1.95 m 越过横向 ±1 m 边界，最后虽到 x ≈ 7.77 m，路线仍失败。等 2 或 3 s 同样失分。可对照 `demo/7200/panel.csv`、`original/7200/panel.csv` 和相应 `replay` 下的轨迹。

按 [#617](https://github.com/Mtrya/go2-stride/issues/617) 的开发筛选，需原始设置保留至少 20/22、常规无新增跌倒，三组直行至少 4、14、17 项，同时满足站姿、四足支撑与持续大指令响应。5600 和 7200 都未过关。7200 极端输入下仍响应，4.14 s 跌倒。原始碎块失败轨迹还记录到[同足反向接触](https://github.com/Mtrya/go2-stride/issues/639)，见 `evaluation/7200/contacts.json`，不能把失分全部归因于策略。

## 站姿与步态

- 原始 70、120 mm 台阶，0.45、1.00、1.20 m/s 各立即出发或等待 0.60 s，5600 和 7200 在两种高度均登顶 6/6。登顶只要求越过平台入口。两者还走完了 120 mm 默认三挡的下楼段。
- 看 `evaluation/7200/stance` 和 `gait-history`，站立、蹲下、起立高度约 0.309、0.196、0.309 m，站立与再起立稳态均四足着地。前后小腿关节均角差从 0400 的 0.729、0.796 rad 降到 5600 的 0.082、0.174，再到 7200 的 0.019、0.094。7200 在 0.90 m/s 实测 0.929，两组独占对角支撑各占 28%。2.80 m/s 实测 2.843，腾空占 24%。录像末段接触条恢复为四条连续实线。
- 一挡仍拖脚。从静止或 1.00 m/s 切入 0.35 m/s，取目标段末两秒，7200 实测 0.353、0.355 m/s。两次均没有离地至少 60 ms 后再落地的完整摆动，5600 同样为零。7200 两前足在法向力超过 10 N 时累计切向滑移分别约 221/236、246/226 mm。见 `entry/response.csv` 和 `entry/slip.csv`。[此前的摆动观察](https://github.com/Mtrya/go2-stride/issues/648)须连同进入一挡前的指令历史解读。

## 训练和复跑

[代码版本](https://github.com/Mtrya/go2-stride/commit/7fd8f391921077d5a2b3106fc74ee929c1b8387f)，Colab T4，Genesis 1.5.0，PyTorch 2.15.0+cu132。两轮均用 seed 1、1,024 环境 × 24 步 × 2,400 次更新，各 58,982,400 条转移。沿用八档速度、摩擦倍率 0.75–1.25、Kp/Kd ±10% 和站姿权重 0.30，无教师。继承网络、动作标准差与观测归一化统计，重建优化器和课程。镜像增强后两套归一化计数均由 157,286,400 增至 275,251,200，再至 393,216,000。两次先用 416、832 环境各检查 32 次，正式训练循环分别用时 6,424 和 6,785 s。第二轮短测客户端中断，从原实例取回完整记录并核验，无重复训练。单种子结果不代表跨种子稳定性。

下载复现包至空目录，按[本机验证环境](staged-hardening.md#训练和复跑)准备 Mesa EGL、FFmpeg、ffprobe 和字体。下例复跑第二轮，第一轮单独在另一空目录改用 `part=continuation` 并核对对应摘要。

```sh
set -eu
part=layouts
gh release download go2-570-local-rerun -R Mtrya/go2-stride -p "go2-final-$part.tar.gz"
tar -xzf "go2-final-$part.tar.gz"
mkdir source
tar -xzf "final-$part/eval-source.tar.gz" -C source
cd source
uv sync --locked
uv pip install pillow==13.0.0
bash "../final-$part/scripts/reproduce.sh" "../final-$part" ../replay
```

| 文件 | SHA-256 |
| --- | --- |
| go2-final-continuation.tar.gz | `09fc81dbfc2732f1a9fe55643fd44d4ccb72e553fbb8bcd0377563b54ec759bc` |
| go2-final-layouts.tar.gz | `cf55b0f572ddde5476afe4070029dd86b410546647db371206e4ebedb67fb576` |
| go2-final-5600.pt | `4314002d13e7f29f85634f4d96a601091ee282568e57cee5c4adc814bf404122` |
| go2-final-7200.pt | `3814059cc4d28db1cb342977b5c7e81bb73d2d7707c636567dbfa4941435ce48` |

从两包各自的源码和权重完整复跑。第一轮 1,454 份 CSV、648 份 JSON，第二轮 1,617 份 CSV、716 份 JSON。每轮另有 12 份 NPZ 内的 72 个数组、67 张 PNG、3 段 MP4。JSON 按解析值、数组按元素、其余按文件摘要比对，本机均一致。

若需重训，将各包 `colab` 下 `inputs.sha256`、`source.tar.gz`、`run.sh`、`final.toml` 和起点 `policy-3200.pt` 或 `policy-5600.pt` 放入新 Colab GPU 实例的空目录，依次执行 `bash run.sh qualify`、`bash run.sh formal`。归档的 `colab/formal/continuation/policy-1600.pt` 在第二轮对应累计 7200。只体验候选可在仓库根目录运行以下命令。

```sh
gh release download go2-570-local-rerun -p go2-final-7200.pt
uv run --locked go2-demo --checkpoint go2-final-7200.pt --terrain stairs --split rough-development
```
