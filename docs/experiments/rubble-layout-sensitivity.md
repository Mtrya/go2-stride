# 固定开发难度的碎块布局验证

发布前视候选 0400 在开发集通过碎块常规和 0.90 m/s 直行，在预留集两个用例都未完成路线。预留集同时改变了碎块的高度参数和布局。本轮固定开发高度参数，检查单独改变布局能否重现路线失败。若六个指定新布局中至少两个在任一模式失分于路线，就检查卡滞、偏出赛道和摔倒，作为是否增加同一难度训练布局的依据。Rudin 等将程序化地形类别与难度分级，提供了分开检验几何抽样和难度的动机。 [验证 #608](https://github.com/Mtrya/go2-stride/issues/608) · [发布候选固定验收](perceptive-final-local-rerun.md) · [Rudin 等，§3.1](https://proceedings.mlr.press/v164/rudin22a/rudin22a.pdf#page=4)

## 方法与复跑

Linux CPU、MuJoCo 4.1.0，评估器提交 `b7d1600e58f41bcafe84efced2fbf5b52c8e0592`。发布候选 0400 的 SHA-256 为 `c53474fdd13bc56afd36e20f6b30fe5ecad297211f38c44cbb17c449890634e2`。固定 0.12 m 高度参数、0.05 m 高程格距、真实前视和正式开发指令。每个 seed 共用一份碎块场景，分别运行常规的停走转向和 0.90 m/s 直行。终点在 x=3.20 m。4919 是开发基准，4920–4925 是此次诊断 seed。两条 4919 回放的速度、机身和足端 CSV 与既有开发验收逐字节一致。 [发布权重](https://github.com/Mtrya/go2-stride/releases/tag/go2-570-local-rerun) · [轨迹、场景参数、录像与脚本](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-rubble-layout-development.tar.gz)

```bash
git switch --detach b7d1600e58f41bcafe84efced2fbf5b52c8e0592
fixture=/path/to/extracted-archive
PYTHONPATH=src:. uv run --locked python "$fixture/rubble_layout_replay.py" \
    /path/to/full/policy-0400.pt /path/to/new-result
```

## 结果

| Seed | 常规路线 | 常规四足停稳接触率 | 常规最大 x（m） | 直行路线 | 直行最大 x（m） |
| --- | --- | ---: | ---: | --- | ---: |
| 4919 | 完成 | 100% | 4.18 | 完成 | 6.57 |
| 4920 | 未完成 | 30% | 1.55 | 未完成 | 1.51 |
| 4921 | 完成 | 100% | 4.46 | 完成 | 6.65 |
| 4922 | 未完成 | 100% | 0.99 | 完成 | 4.89 |
| 4923 | 未完成 | 100% | 1.60 | 完成 | 6.73 |
| 4924 | 完成 | 100% | 4.29 | 完成 | 6.50 |
| 4925 | 完成 | 100% | 4.30 | 未完成 | 2.07 |

14 条回放都未摔倒或越出赛道。四个新布局共五条回放未到终点。取每条失败回放最后一次纯前进指令的末 100 个控制样本，机身纵向净位移在 −9.8 至 +0.7 mm 之间。三个失败的常规用例在这 100 个样本中均由右前足和两只后足持续支撑，左前足始终离地。两条失败直行仍有前足接触变化。4925 的常规用例完成路线，但左斜行纵向速度误差超限。表中的接触率来自地形停步评分窗，和末段持续抬脚所处的时间窗不同。

## 结论

保持开发高度参数时，布局变化已能重现碎块路线失败。这组失败集中在赛道内卡滞，同一布局下两种指令也可能出现不同结果。证据支持用同一份起点和相同训练预算比较单布局与多布局的碎块课程，分别检查常规重新起步和持续直行。六个诊断 seed 用于定位当前权重的弱点，正式预留种子 7907 未参与本轮回放和选择。

## 同难度多布局训练对照

[#609](https://github.com/Mtrya/go2-stride/issues/609) 用同一起点比较每个碎块难度一份与四份训练几何，以验证增加布局是否能减少卡滞。沿用五档课程、原碎块与其他地形比例、指令及奖励。处理组保留原布局，并在每个难度增加三个训练种子，布局均匀分配给同组碎块环境。各布局的地形碰撞和前视均读取对应高程场。两臂初始化自同一发布 0400，均用 1024 环境、24 步 rollout、seed 1、200 次更新，共 4,915,200 个环境步次。两臂共同使用 0.00006 初始学习率和 0.00012 上限，以减小续训时已通过能力的漂移。

Colab Tesla T4 上顺序训练，Python 3.13.18、Genesis 1.5.0 与 PyTorch 2.15.0+cu132，源码为 `1c8d3f80017696f005e81e64e17e2bf3257558eb`。新增布局占用相邻地形带，降坡与下台阶场景随之横向平移，局部几何、种子和指令保持一致。资格检查每臂 104 环境和 32 次更新。处理的四个布局分别完成 3、4、4、3 个回合，覆盖前两档。正式验收在本机 Linux CPU、MuJoCo 4.1.0 运行，两臂各测第 100、200 次。预先要求处理相对同期对照多完成至少两条布局诊断路线，而且相对冻结 0400 恢复至少两条失败路线。正式预留还要求保留冻结起点通过的正式开发项、下台阶和冲刺停步。诊断面板沿用本记录的七个碎块 seed 与两条指令。

将训练归档中的源码、脚本、两份 TOML 和发布起点 `candidate-0400.pt` 放在干净的 Colab 运行时 `/content`，执行下面两条命令。脚本先核对权重 SHA-256，再分两阶段运行资格检查与正式训练。

```bash
bash /content/setup-rubble.sh
bash /content/train-rubble.sh
```

在本机使用与训练提交共享同一套 MuJoCo 评估代码的主线提交，用同一脚本逐权重复跑正式开发、两个补充用例和七布局面板。

```bash
git switch --detach a1fad1f9210a35e468f4d21d871c74139b9636dc
fixture=/path/to/extracted-archive
for arm in control diverse; do
    for step in 0100 0200; do
        weights="$fixture/rubble-formal-$arm/policy-$step.pt"
        bash "$fixture/validate-rubble-runs.sh" "$weights" "replay-$arm-$step" \
            "$fixture/replay-rubble-panel.py"
    done
done
```

两臂各完成 200 次更新，各用约 540 s。实际配置除碎块布局数和相应的场景列表外一致。最高难度 120 mm 档，对照完成 671 个回合，失败 7 个。处理四个布局分别完成 170、170、168、162 个回合，合计 670 个，失败 3 个。四个布局都进入最高档。 [训练源码、配置、权重、日志和验收轨迹](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-rubble-layout-paired-training.tar.gz)

| 权重 | 常规路线 | 直行路线 | 相对 0400 恢复的路线 | 正式开发 | 补充下台阶 / 冲刺停步 |
| --- | ---: | ---: | ---: | ---: | --- |
| 发布 0400 | 4/7 | 5/7 |  | 20/21 | 通过 / 通过 |
| 对照 100 | 3/7 | 3/7 | 1 | 15/21 | 失败 / 通过 |
| 处理 100 | 2/7 | 4/7 | 0 | 15/21 | 失败 / 通过 |
| 对照 200 | 2/7 | 2/7 | 1 | 16/21 | 失败 / 通过 |
| 处理 200 | 4/7 | 3/7 | 1 | 15/21 | 失败 / 通过 |

第 200 次处理比同期对照多完成三条路线。与发布起点相比，它只恢复了 4922 常规，并失去 4919 的两条路线和 4923 直行。恢复的 4922 常规在对照组也可走完。两臂第 100 次均未完成 4919 的原常规与直行，第 200 次仅对照恢复原常规。四份权重均未通过原碎块直行，原方案通过的补充下台阶也都失分。两份第 200 次权重均未通过四挡冲坡。部分地形仍呈现典型卡滞，例如处理 200 的 4925 直行最远 x=1.98 m，末 100 个控制样本只前进约 1 mm。

这一个种子下，四布局训练减轻了第 200 次相对于同期单布局的退化，但未达到相对冻结起点恢复至少两条路线、同时保留正式开发能力的条件。继续使用发布 0400。本轮两臂未进入预留验收。训练源码随归档保留，主线记录这一对照的实际结果。

## 实际训练布局上的速度对照

[#616](https://github.com/Mtrya/go2-stride/issues/616) 检查正式直行速度是否足以使处理 0200 在熟悉布局上卡住。从实际训练配置还原最高 120 mm 档的四个碎块场景，另取开发基准 4919 和诊断布局 4920。使用冻结的处理 0200（SHA-256 `ea4b0b2fb2fb327cd2fea1ab891d925d6cf3faa61f2ac3b81b31582bef9cdf5a`），各先站 0.60 s，再走 8.00 s。每个布局仅改变纯前向速度，使用训练常规值 0.50 m/s 和正式直行值 0.90 m/s。两组都按原路线的 x=3.20 m 和侧向边界评分。Linux CPU、MuJoCo 4.1.0，评估器提交 `0709426b7c7c6413619ad78d7a0b81f8a4e3d16f`。两个开发布局的 0.90 m/s 轨迹与上节检查点验收逐字节一致。 [速度对照轨迹和复跑脚本](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-rubble-training-speed-replay.tar.gz)

```bash
git switch --detach 0709426b7c7c6413619ad78d7a0b81f8a4e3d16f
fixture=/path/to/extracted-speed-archive
training=/path/to/extracted-training-archive
PYTHONPATH=src:. uv run --locked python "$fixture/rubble_training_speed.py" \
    "$training/rubble-formal-diverse/policy-0200.pt" \
    "$training/rubble-formal-diverse/config.json" /path/to/new-result
```

| 布局种子 | 0.50 m/s | 0.90 m/s |
| --- | --- | --- |
| 训练 8589934621 | 完成，7.88 s | 未完成，最大 x=1.65 m |
| 训练 8590000157 | 未完成，最大 x=2.98 m | 完成，4.56 s |
| 训练 8590065693 | 未完成，最大 x=2.47 m | 未完成，最大 x=1.42 m |
| 训练 8590131229 | 未完成，最大 x=2.16 m | 未完成，最大 x=1.65 m |
| 开发 4919 | 完成，7.68 s | 未完成，最大 x=2.09 m |
| 诊断 4920 | 完成，7.68 s | 未完成，最大 x=1.55 m |

12 条回放均无摔倒或越界。减速恢复了两个开发侧布局的通行，在训练布局上则出现两个方向的反转，两种速度各只完成 1/4。训练种子 8590065693 和 8590131229 在低速末 100 个样本中的净位移均不足 1 mm。训练种子 8590000157 低速组最后还在前进，但时限内未到终点。熟悉几何上的普遍低速失分达到了匹配两个模拟器的复核条件。Genesis 训练日志来自采样回合，现有结果可定位速度和卡滞，跨引擎原因需用同权重、同几何和同指令直接复跑。

## 同布局的确定性 Genesis 与 MuJoCo 对照

[#619](https://github.com/Mtrya/go2-stride/issues/619) 将上一节同一处理 0200、四个最高档训练布局与两条固定指令带回 Genesis。用策略的确定性动作，固定摩擦倍率为 1，关闭随机前视干预，统一出生姿态、0.315 m 高度目标、20 ms 控制步长和动作缩放。对四个种子核对局部几何与初始站姿，选取四个地表探针，Genesis 高程与 MuJoCo 射线高度相差不超过 0.08 mm。Genesis 到达终点即结束该条记录，MuJoCo 按原协议继续运行。两侧使用相同的侧向边界与终点坐标，并沿用各自的接触求解、驱动和摔倒检测。Genesis 独立复跑两次，八条轨迹逐字节一致。Linux CPU、Genesis 1.5.0、MuJoCo 4.1.0。 [Genesis 轨迹和复跑脚本](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-rubble-engine-replay.tar.gz) · [MuJoCo 原始复跑](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-rubble-training-speed-replay.tar.gz)

先按上节复跑 MuJoCo 得到包含可载入场景的结果目录。从训练归档解压 `rubble-source.tar.gz` 到空目录，进入源码目录后执行以下命令。

```bash
fixture=/path/to/extracted-engine-archive
training=/path/to/extracted-training-archive
uv sync --locked --extra genesis
PYTHONPATH=src:. uv run --locked --extra genesis python "$fixture/rubble_genesis_replay.py" \
    "$training/rubble-formal-diverse/policy-0200.pt" \
    "$training/rubble-formal-diverse/config.json" /path/to/mujoco-result /path/to/new-result
```

| 布局种子 | Genesis 0.50 / 0.90 m/s（到达时间） | MuJoCo 0.50 / 0.90 m/s |
| --- | --- | --- |
| 8589934621 | 7.84 s / 4.38 s | 7.88 s / 未完成 |
| 8590000157 | 7.68 s / 4.46 s | 未完成 / 4.56 s |
| 8590065693 | 7.70 s / 4.52 s | 未完成 / 未完成 |
| 8590131229 | 7.66 s / 4.56 s | 未完成 / 未完成 |

同布局同指令的八个配对里，Genesis 全部通过，MuJoCo 仅两条通过。三个低速差异达到预定复核阈值。训练种子 8590065693 与 8590131229 的低速 MuJoCo 末 100 个样本中，右前足一直离地，其他三足一直接触，纵向净位移不足 1 mm。对应 Genesis 轨迹最后 100 个样本仍轮换支撑并分别走过 0.87、0.88 m，到达终点。Genesis 的足端信号取竖向力大于 1 N，MuJoCo 取几何接触，二者用于各引擎内部判断支撑时序。

当前固定权重在训练布局上已能在 Genesis 执行这两档指令，持续推进的差异出现在迁移后的执行链。优先用固定场景比较接触与关节驱动，再决定随机化需要覆盖哪些参数。现有回放没有将差异归因于某一个具体参数。 [硬化任务 #617](https://github.com/Mtrya/go2-stride/issues/617)

## 低速线性摩擦对照

[#621](https://github.com/Mtrya/go2-stride/issues/621) 检查接触摩擦在现有随机化幅度附近的变化能否恢复低速推进。复用处理 0200、训练最高档四个布局、0.60 s 静止和 8.00 s 的 0.50 m/s 直行。MuJoCo 评估器把所有模型几何的线性摩擦系数统一乘 0.75、1.00 和 1.25，保留扭转和滚动系数。预先要求同一处理至少恢复两条失败路线并保留基准通过路线。Linux CPU、MuJoCo 4.1.0，评估器提交 `6ec415d8508cf827ee4d9c3e5edea1e2a190645d`。1.00 的四条轨迹和已有低速对照逐字节一致。 [轨迹和脚本](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-rubble-contact-friction.tar.gz)

```bash
git switch --detach 6ec415d8508cf827ee4d9c3e5edea1e2a190645d
fixture=/path/to/extracted-friction-archive
training=/path/to/extracted-training-archive
PYTHONPATH=src:. uv run --locked python "$fixture/rubble_contact_friction.py" \
    "$training/rubble-formal-diverse/policy-0200.pt" \
    "$training/rubble-formal-diverse/config.json" /path/to/new-result
```

| 种子 | 0.75 最大 x（m） | 1.00 最大 x（m） | 1.25 最大 x（m） |
| --- | ---: | ---: | ---: |
| 8589934621 | 3.60，完成 | 3.54，完成 | 1.44 |
| 8590000157 | 1.77 | 2.98 | 1.25 |
| 8590065693 | 1.25 | 2.47 | 1.65 |
| 8590131229 | 2.28 | 2.16 | 2.11 |

十二条回放均未摔倒。降低摩擦保住唯一通过路线，增加摩擦使这条路线也卡住。两个处理都没有恢复原失败路线。种子 8590065693 的未支撑足随摩擦从右前变为左前，另外三足仍持续接触。种子 8590131229 在三种倍率下均呈相同的三足持续支撑。8590000157 在基准末段仍前进约 0.26 m，两个处理均在更早位置停滞。这个幅度内统一调整线性摩擦未能恢复推进，接触求解、驱动或不同扰动的作用仍可独立验证。

## 卡滞后的短时推力

[#624](https://github.com/Mtrya/go2-stride/issues/624) 检验发布 0400 在仍接收前进指令时，短时推力能否让已经卡住的策略重新迈步。固定开发 seed 4919 的 1.00 m/s 与诊断 seed 4920 的 0.90 m/s，以同样的评估入口在 5.20 s 沿世界 +x 施加 0、8 或 16 N，共 0.16 s。时限和 x=3.20 m 终点不变。六条推力前的三个 CSV 前缀逐字节配对，零推力轨迹与既有回放一致。Linux CPU、MuJoCo 4.1.0，评估器提交 `b40e83beeaa79789b2eee079e943fd4ddbc2ca71`。 [轨迹及复跑脚本](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-rubble-stall-recovery.tar.gz)

```bash
git switch --detach b40e83beeaa79789b2eee079e943fd4ddbc2ca71
fixture=/path/to/extracted-archive
PYTHONPATH=src:. uv run --locked python "$fixture/rubble_stall_recovery.py" \
    /path/to/full/policy-0400.pt /path/to/new-result
```

4919 在施力前位于 x=2.140 m。16 N 分支右前足在 5.68 s 再次着地，比零推力的 6.00 s 早 0.32 s，但在最后 100 个控制样本只前进 3 mm，最终停在 x=2.145 m。8 N 分支与零推力都停在 x≈2.144 m。4920 在施力前位于 x=1.513 m，施力后的最大 x 在三支均约为 1.515 m。三个分支第一次接触状态变化均发生在 5.24 s，右前足离地。六条均未完成路线且无摔倒。测试的两档短时推力能改变个别落脚时点，持续推进仍需不同的足端或动作条件。
