# 动作尺度 0.95 / 1.0 的上限检验（#568）

对应 Issue：[#568](https://github.com/Mtrya/go2-stride/issues/568)，延续 [#560](https://github.com/Mtrya/go2-stride/issues/560)/[#562](https://github.com/Mtrya/go2-stride/issues/562)/[#564](https://github.com/Mtrya/go2-stride/issues/564)/[#566](https://github.com/Mtrya/go2-stride/issues/566) 的动作幅值路线。

## 问题与判据

#566 的诊断显示，0.85 动作尺度在 3.5 命令下仍有 6.4% 的归一化动作饱和（max |a| = 0.983）。本轮检验：把 `action_scale_rad` 提到 0.95 或 1.00，能否把 3.5 命令的饱和率降到 <2%、出现 ≥0.10 s 的持续飞行相，同时保持开发集/预留集不低于 #564。

## 做法

- 起点 #564 `policy-0400`，SHA-256 `f94be1327a736f433888d0dc167edc0c21c0fc4e12cdcfc2117640e80f41044b`。
- 配置从 #566 的 cmd35 配方复制，只改 `action_scale_rad`：`configs/perceptive-v2-stage-c-flight-085-cmd35-scale95.toml` 与 `-scale100.toml`。
- 两臂各 400 次、1024 envs、seed 1、Colab T4，`--allow-action-scale-change`。
- 评估：开发集/预留集 17 项（`--no-video`）、`stairs-down`/`sprint-stop`、0200/0400 极速探针（2.8/3.0/3.2/3.5）、0400 动作饱和（2.8/3.5）。

## 结果

### 训练

| 臂 | 末次 reward | falls | vx RMSE | 用时 |
| --- | ---: | ---: | ---: | ---: |
| 0.95 | 2.62 | 0 | 0.106 / 0.071 / 0.188 | 1072 s |
| 1.00 | 2.58 | 1 | 0.136 / 0.078 / 0.194 | 1075 s |

0400 权重 SHA-256：0.95 `103c9122a295…`，1.00 `4325ce4470be…`。

### 动作饱和（0400）

| 尺度 / 命令 | max \|a\| | p95 | 饱和率 |
| --- | ---: | ---: | ---: |
| 0.85 / 3.5（#566 臂 A） | 0.983 | 0.954 | 6.4% |
| 0.95 / 3.5 | 0.962 | 0.929 | **1.5%** |
| 1.00 / 3.5 | 0.939 | 0.896 | **0%** |

0.95 在 2.8 命令为 0.5%，1.00 在 2.8 为 0%。

### 极速与离地

| 臂 / 检查点 | 2.8 命令 | 3.0 | 3.2 | 3.5 | 最长连续离地 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.95 / 0200 | 2.811 | 3.040 | 3.260 | **3.612** | 0.02–0.04 s |
| 0.95 / 0400 | 2.776 | 2.985 | 3.174 | 3.494 | 0.02 s |
| 1.00 / 0200 | 2.770 | 3.003 | 3.240 | 3.598 | 0.02–0.04 s |
| 1.00 / 0400 | 2.729 | 2.942 | 3.152 | 3.470 | 0.02–0.04 s |
| #564 / 0400（0.85） | 2.819 | 3.043 | 3.265 | 3.572 | 0.02–0.04 s |

均未摔倒。`airborne_fraction` 在 3.5 命令为 22–36%，但最长连续离地仍是 0.02–0.04 s：饱和清除后仍没有持续飞行相。

### 验收

| 臂 | 开发集 | 预留集 | `stairs-down` | `sprint-stop` |
| --- | ---: | ---: | --- | --- |
| 0.95 | 13/17 | 11/17 | 失败 | 通过 |
| 1.00 | 10/17 | 11/17 | 失败 | 通过 |
| #564（0.85） | 14/17 | 13/17 | 失败 | 通过 |

- 0.95 开发集失败 `ramp`、`obstacles`、`rubble`、`push-forward`；预留集失败 `ramp`、`stairs`、`obstacles`、`rubble`、`push-forward`、`high-friction`。
- 1.00 开发集失败 `ramp`、`stairs`、`obstacles`、`rubble`、`push-forward`、`low-friction`、`high-friction`、`ramp-platform`；预留集失败 `stairs`、`obstacles`、`push-left`、`push-forward`、`low-friction`、`high-friction`。

## 结论

1. **动作饱和可以清除，但飞行相没有出现。** 0.95 把 3.5 命令饱和从 6.4% 降到 1.5%，1.00 降到 0%，两臂极速 3.47–3.61 m/s、最长连续离地仍只有 0.04 s。动作幅值不是飞行相的杠杆。
2. **继续加幅值的代价是地形与抗扰退化。** 开发集从 #564 的 14/17 降到 13/17（0.95）和 10/17（1.00）；`ramp` 在两臂都转为失败，1.00 还新增 `stairs`、`low-friction`、`high-friction` 失败。
3. **按 #568 的优先级纠偏收束。** 极速单点微调到此为止，不再开 1.1 rad 等后续臂；项目头号缺口是纯本体核心策略（#556，旧底座 4/17），接下来把 Colab 切到该单。

## 产物

- 数据：`assets/action-scale/`（两臂开发集、预留集、诊断、极速与动作饱和 summary）。
- 权重与训练日志：Release `go2-568-action-scale`。
- 配置：`configs/perceptive-v2-stage-c-flight-085-cmd35-scale95.toml`、`-scale100.toml`。
