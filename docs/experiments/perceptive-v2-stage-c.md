# 前视 v2 阶段 C：正交高度采样后的主线续训

[#509](https://github.com/Mtrya/go2-stride/issues/509) 在 [#503](https://github.com/Mtrya/go2-stride/issues/503) 修好高度采样与地形/高速/停步的耦合后，从 [H6 `policy-0400`](https://github.com/Mtrya/go2-stride/releases/tag/go2-496-height-ablation)（开发集 11/17）续训主线，检验“正交蹲起 + 全速/高地形”能否同时成立。

## 问题与判据

- 开发集不低于 H6 0400 的 11/17，且 `stairs`/`obstacles`/`rough` 至少一项转为通过；
- 0.4 m/s 四足着地从 H6 的 57.5% 回落到 ≤52%，视觉判读不再是贴地拖步；
- `height` 用例的 `crouch`/`low-walk` RMSE 相对 abs20 的 0.0429/0.0485 继续下降；≤0.035 则用例通过。

## 运行配置

- 配方：[configs/perceptive-v2-stage-c.toml](../../configs/perceptive-v2-stage-c.toml)，源码提交 `2471e2e`。
- 1024 环境 × 900 次更新，seed 1，Tesla T4（Colab `go2-joint-409j`）；从 H6 `policy-0400`（SHA-256 `8386f80a77551818ecfe0e83a6a73e0eccd3fb795a091afaacb0e62f2c9ba609`）续训。
- 关键设置与 stage B 相同：全速 `[-1.0, 2.8] m/s`、120/130 mm 台阶/障碍、25% 下行、Miki 高程噪声、`maneuver_fraction = 0.12`、台阶/障碍各 50% 固定最高档；高度项 `base_height = 6.0`、`base_height_loss = "absolute"`、`height_command_fraction = 0.35`、`height_command_max_speed_m_s = 0.6`（地形/高速固定 0.315 m，平地低速 35% 蹲起）。
- 评测：开发集 0900/0700/0500（`--split dev --no-video`）；0.18/0.24/0.27/0.31 m 四档站高探针；0.4/1.2/2.0 m/s 接触统计；`stairs-down`/`sprint-stop` 补充诊断；关键场景录像交独立视觉判读。

## 训练过程

900 次更新用时 2,428.8 s（40.5 min），22,118,400 条转移。末次 reward 2.451、falls 0、vx/vy/yaw RMSE 0.259/0.084/0.177（初始化分别为 0.314/0.111/0.207）。高度课程在约 300 次内降下界到 0.16 m 并保持上界 0.32 m，窗口误差从 0.046 缓降到 0.041，始终高于 0.05 m 的晋级阈值以下所需水平；停滞终止全程 136 次。

## 开发集

| 检查点 | 通过 | 失败用例 |
| --- | ---: | --- |
| 0900 | **12/17** | `height`、`stairs`、`obstacles`、`rubble`、`push-forward`、`extreme` |
| 0700 | 10/17 | 另失 `rough`、`low-friction`、`push-forward` |
| 0500 | 11/17 | 另失 `low-friction`、`push-forward` |

0900 通过 `stand`、`stop-after-lateral`、`stop-after-yaw`、`walk-and-trot`、`running-stop`、`speed-change`、`six-directions`、`ramp`、`rough`、`push-left`、`low-friction`、`high-friction`，补充项 `ramp-platform` 通过。这是目前开发集最好成绩（H6/H12 为 11/17、8/17，阶段 G 为 10/17），且 `rough` 首次在 v2 主线转通过。

## 高度响应

- `height` 用例：`crouch`（0.16 m）RMSE **0.0798**、`low-walk`（0.18 m）**0.0871**、`rise` 0.0084、`rise-while-walking`（0.27 m）0.0197。
- 四档站高探针 0.18/0.24/0.27/0.31 m 实测 **0.242/0.255/0.266/0.296 m**（abs20 为 0.210/0.241/0.263/0.308，H6 为 0.316–0.348）。
- 相比 abs6（0.0825/0.0912）略好，但仍明显差于 abs20（0.0429/0.0485）：正交采样与 `base_height = 6.0` 没有换回 abs20 的蹲起幅度，低目标仍只下到约 0.24 m。

## 步态

| 指令 | 对角支撑 A/B | 四足着地 | 腾空 | 摆动离地均值 | 最小 |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.4 m/s | 18.5% / 16.5% | **56.0%** | 0.0% | 23.8 mm | 12.7 mm |
| 0.9 m/s | 26.0% / 25.5% | 36.5% | 0.0% | 28.5 mm | 13.0 mm |
| 1.2 m/s | 27.5% / 30.0% | 28.0% | 0.0% | 29.6 mm | 12.5 mm |
| 2.0 m/s | 32.5% / 30.5% | 26.5% | 1.5% | 32.0 mm | 12.5 mm |

0.4 m/s 四足着地从 H6 的 57.5% 降到 56.0%（H6 初始化时为 49.5%），摆动离地从 20.8 mm 升到 23.8 mm；仍高于 52% 的判据，拖步没有消失。0.9–1.2 m/s 保持对角交替，2.0 m/s 开始出现短腾空。

## 补充诊断

- `stairs-down` 只差 `descent/vx_rmse`（0.186 m/s），与 H6 相同；`sprint-stop` 通过（末段 2.8 m/s 冲刺后停步，站立段四足着地 1.0）。
- 独立视觉判读（height、stairs 失败录像）：高度序列中机身全程保持站高，蹲起段看不出下降；stairs 序列停在第一级台阶前，前足始终留在台阶底部地面，没有尝试抬脚上台。两段都没有摔倒或明显失稳。
- 0.4 m/s 平地录像（1 s 站 → 4 s 前进 → 1 s 站，2 fps 抽帧）：机器人持续前进，摆动腿可见离地间隙，呈对角交替，没有肉眼可见的贴地拖步或滑动；机身姿态平稳。静止抽帧的局限是可能漏掉快速擦地，接触统计仍以 56.0% 四足着地为准。

## 结论

- 判据 1 满足：开发集 12/17 高于 H6 的 11/17，且 `rough` 转通过，是越障放宽在真崎岖地形上生效的直接证据；`stairs`/`obstacles` 仍未过，`rubble` 和 `push-forward` 也未恢复。
- 判据 2 未满足：0.4 m/s 四足着地 56.0% > 52%，只比 H6 好 1.5 个百分点；但摆动离地升高 3 mm，独立视觉判读未见贴地拖步、可见摆动腿离地和对角交替。按判据的数值部分仍算未通过。
- 判据 3 未满足：`crouch`/`low-walk` RMSE 0.0798/0.0871，比 abs20 的 0.0429/0.0485 差，接近 abs6 水平。正交采样把高度项从“全环境强压”里解放出来，但 0.16–0.18 m 的低蹲没有学会。
- 按 #509 的约定，不在同一配方上继续加高度权重；阶段 C 保留为“地形泛化最好的 v2 候选”，高度能力另开机制（例如独立高度条件模块或专门蹲起样本）再试。
