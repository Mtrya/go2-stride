# 固定状态下的高度指令响应

[#410](https://github.com/Mtrya/go2-stride/issues/410) 的蹲起回放显示，目标高度从 0.16 m 调到 0.27 m 后，四份纯本体策略的实测平均高度各自变化不到 1 mm。为判断策略当下的动作对该字段有多敏感，可固定已存的 Actor 观察，逐帧比较两个高度命令下的关节目标。

从 [低姿行走参考发布包](https://github.com/Mtrya/go2-stride/releases/tag/go2-proprioceptive-low-walk-reference) 解出 `proprioception-low-walk-reference-results.tar.gz`，在仓库根目录运行以下命令。对同一权重的其他参考状态组分别运行，保持输入文件不变再比较新旧权重。

```sh
uv run --locked python tools/probe_height_response.py \
  /path/to/proprioception-low-walk-reference-control/policy-0100.pt \
  /path/to/proprioception-low-walk-references/control/rise.npz \
  outputs/height-response-control-0100-rise --low 0.16 --high 0.27
```

输出包括权重和参考文件的 SHA-256、各帧十二个关节目标的有符号差，以及逐帧 RMS 差的中位数和第 90 百分位数。差值为高指令分支减去低指令分支，单位是弧度。

| 权重 | 蹲下 / mrad | 起身 / mrad | 低姿走 / mrad |
| --- | ---: | ---: | ---: |
| 对照 50 | 2.73 | 3.79 | 3.00 |
| 对照 100 | 3.08 | 4.31 | 3.45 |
| 教师参考 50 | 2.21 | 2.52 | 2.52 |
| 教师参考 100 | 2.62 | 2.93 | 2.81 |

上表为逐帧 RMS 差的中位数。蹲下和起身使用 0.16／0.27 m，低姿走使用 0.18／0.27 m。四份发布权重在 22,400 个配对状态中的最大单关节目标差为 14.80 mrad。固定状态诊断衡量单步动作响应，蹲起、触地和速度仍按 [#372 的闭环规程](https://github.com/Mtrya/go2-stride/issues/372) 评估。[原始回放复核](https://github.com/Mtrya/go2-stride/issues/410#issuecomment-7488147663)

## 从低姿启动的闭环对照

此前闭环从默认站姿开始。为区分“没有从站姿降下去”和“已经处在低位也不会保持”，用 [已发布的纯本体 Demo 权重](https://github.com/Mtrya/go2-stride/releases/tag/go2-proprio-height-cpu-baseline) 在平地开发场景从同一 0.180 m 低姿启动。速度和转向指令都为零。通过 MuJoCo 正向计算将初始四足触地间隙对齐至 −0.1 mm，清零关节和机身速度及上一动作，确认初始没有足外触地或关节触限。[MuJoCo 正向计算接口](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-forward)

四路重放各 3 s。策略两路只改变高度指令。另两路用相同的模型、初始状态、控制周期和 PD 增益，分别保持初始关节目标，以及在该目标上将大腿伸展 0.15 rad、小腿伸展 0.30 rad，以补偿承重后的下沉。该偏移是本次平地对照的固定关节偏移。逐步轨迹、初始关节状态和独立脚本见 [低姿启动发布包](https://github.com/Mtrya/go2-stride/releases/tag/go2-410-crouched-reset)。实测使用 MuJoCo 4.1.0 WASM CPU，源码为 `88066627473e829f73bac4a40f9c288796abf3c1`，Demo 权重 SHA-256 为 `45cd2f51e9d83db1f1745b4927ecc08c5275d19da6a6b925267f3d1fe8856aa4`。解包后，Linux 原生 MuJoCo 可从同一版本工作树运行脚本：

```sh
uv run --locked python /path/to/run_crouched_reset.py /path/to/go2-proprioceptive-run-rough.pt outputs/crouched-reset
```

| 分支 | 首秒均高 / mm | 末秒均高 / mm | 足外触地帧 |
| --- | ---: | ---: | ---: |
| 保持初始关节目标 | 130.84 | 125.67 | 0 |
| 固定关节目标加伸展偏移 | 188.31 | 186.99 | 0 |
| 策略，0.18 m 指令 | 256.43 | 229.58 | 2 |
| 策略，0.27 m 指令 | 257.82 | 229.18 | 2 |

四路各完成 150 个控制步，都没有摔倒或关节触限。策略两路在 0.14 和 0.16 s 出现足外触地，末秒均高只差 0.40 mm。固定伸展偏移能在相同平地模型和控制增益下稳定保持约 0.187 m。这支持把当前权重的低姿问题继续作为学习目标检查，即使直接给定低姿，策略也会离开该高度。此对照只覆盖平地原地保持，蹲起和低姿行走仍按 #372 原规程评估。

## 同一入场轨迹下的起立响应

复用 #372 的平地高度规程。原地起立在第 200 步之后分叉，行走中起立在第 400 步之后分叉。每对在分叉前的速度、机身和四足轨迹一致。分叉后只改变目标高度，一支执行原起立指令，另一支保持刚才的低目标。沿用原规程后半段评分窗。公开纯本体和前视 Demo 分别走完四段 600 步回放，全程无摔倒。 [轨迹、复跑与复算脚本](https://github.com/Mtrya/go2-stride/releases/tag/go2-410-paired-rise)

纯本体原地和行走中的起立指令相对各自保持低目标的对照，分别改变实测均高 −0.04 和 +0.56 mm。前视两种变化为 +6.69 和 +7.96 mm。纯本体保持 0.18 m 低目标时仍以平均 0.244 m 步行。正式评分的行走中起立 RMSE 为 25.70 mm，在 35 mm 门槛内。结合配对可区分评分窗接近站高和随起立指令实际抬升。此诊断供 #410 阶段复核，沿用 #372 原判据。

## 同一入场轨迹下的低姿行走

从 #372 固定规程的第 300 步分叉，两支同时从零速切到 0.40 m/s。原用例给 0.18 m 目标，对照保持 0.27 m。前 300 步速度、机身与足端记录逐行一致。原低姿支的三份 CSV 与已发布开发集逐字一致。两份公开 Demo 的四路各跑完 600 步，均未摔倒。[原开发集](https://github.com/Mtrya/go2-stride/releases/tag/go2-demo-full-dev-baselines)

| 策略 | 0.18 m 指令实测均高 | 0.27 m 指令实测均高 | 降低量 | 0.18 m 指令高度 RMSE |
| --- | ---: | ---: | ---: | ---: |
| 纯本体 | 243.51 mm | 244.16 mm | 0.64 mm | 63.53 mm |
| 前视 | 280.71 mm | 289.90 mm | 9.20 mm | 100.77 mm |

取原低姿行走的最后 50 步。两份原支前向速度 RMSE 分别为 0.074 与 0.076 m/s，评分窗中均无非足触地或关节触限。两份权重的高度误差都超过 #372 的 35 mm 门槛。配对能区分“策略走得比名义站高低”和“策略会随降低目标而降下去”。切到低姿指令后纯本体仍以接近原高度行走。可在 #410 续训里程碑按固定规程复现这项差值。[原始轨迹和复算命令](https://github.com/Mtrya/go2-stride/releases/tag/go2-410-paired-low-walk)

## 新站姿与纯本体续训起点

用同一份已发布纯本体权重在 #445 的控制实现上跑四组固定开发对照。换站高指令、出生高度及控制上限时保留原名义关节角，仍通过站立、慢走和小跑、跑停及六向，共 4/5 项，平地实测站高为 0.229 m。更换名义大腿与小腿角到 0.69 与 −1.38 rad 的两组都只通过站立，高度和慢走转小跑均出现摔倒。原始权重通过 #410 配方的续训检查，换上完整的新控制配置后被入口拒绝。

关节基准同时改动了观测中的关节位置偏差、出生关节姿态和关节命令的中心。回放的回归出现在更换这一组时，尚无法从这四组区分其中各项作用。原配方可作为续训对照，新站姿仍需训练后按固定开发用例验证。[原始轨迹与复跑说明](https://github.com/Mtrya/go2-stride/releases/tag/go2-410-stance-continuation-audit)

### 新站姿冷启动

`configs/proprioceptive-height-tall-stance.toml` 将 [#445](https://github.com/Mtrya/go2-stride/pull/445) 的 0.315 m 站高、2.8 m/s 前进上限、平地高速姿态放宽和 25% 坡道与台阶下行比例接入纯本体训练。复用 #410 的低姿锚点和髋部代价。随机前进范围为 −1.0 至 2.8 m/s，因此纵向不设要求对称速度范围的最小速度幅值。保留 2.0 m/s 直线锚点。旧控制的两份配置可继续复跑原有同起点对照。

先用新输出目录检查短跑是否正常写出日志和权重，再按配方执行种子 1 的 300 次更新。新站姿和动作基准要求从头初始化。

```sh
uv sync --locked --extra genesis
uv run --locked --extra genesis go2-genesis-train --device cuda \
  --config configs/proprioceptive-height-tall-stance.toml \
  --num-envs 64 --rollout-steps 8 --iterations 1 --output outputs/410-tall-smoke
uv run --locked --extra genesis go2-genesis-train --device cuda \
  --config configs/proprioceptive-height-tall-stance.toml --output outputs/410-tall

for update in 0100 0200 0300; do
  uv run --locked python tools/eval_acceptance.py \
    "outputs/410-tall/policy-${update}.pt" "outputs/410-tall-dev-${update}" \
    --split dev --no-video
done
uv run --locked python tools/eval_acceptance.py outputs/410-tall/policy-0300.pt \
  outputs/410-tall-stairs-down --split dev --case stairs-down
```

短跑用 64 个环境，让坡道和台阶各分到至少一个下行环境。检查固定开发报告的蹲下、低姿 0.40 m/s 行走、起立与已有跑停指标。下台阶单独报告。训练日志记录实际低姿步数与以 0.315 m 为中心的站高步数及同一回合内的高低切换。若平地正常站高和低姿仍互相拉扯，结合原姿态对照分别判断命令覆盖和闭环响应。冷启动同时引入多项设定，其表现可用来选候选权重，单项贡献需另做匹配对照。预留场景留到候选冻结后。

### 新站姿下的动作范围对照

用 MuJoCo 4.1.0 WASM 在开发平地直接给 PD 控制器固定关节目标。保留新站姿的名义关节角和增益，通过项目的有界动作映射比较两个缩放值。两组都试了三条四腿对称动作，并分别从足底对齐的初态和名义站姿运行。站姿组先固定名义目标 1 秒，切换时实测高度均为 0.3164 m。每次再执行 150 步，以末秒求均值。

从名义站姿出发，归一化动作每腿为 `(0, 0.99, -0.99)` 时，0.50 rad 组末秒均高为 232.42 mm，0.85 rad 组为 158.50 mm。两组末秒均有 50/50 步四足着地，全程无足外触地或关节触限。0.50 rad 三条站姿分支的最低末秒均高为 208.38 mm。0.85 rad 中还有一条能维持 165.30 mm 的无足外触地姿势，也有一条经历 5 步足外触地。这个试验表明扩大动作范围可以让固定关节目标达到 0.16 m 附近。结论只覆盖这三条对称动作与平地静态支撑。更大的统一缩放也会放大走跑时的动作，因此可把 0.85 rad 作为同预算冷启动对照，继续用固定开发集核对低姿行走、起立和跑停。

```sh
for scale in 0.50 0.85; do
  uv run --locked python tools/probe_tall_crouch_action_scale.py \
    configs/proprioceptive-height-tall-stance.toml "outputs/410-crouch-$scale" --scale "$scale"
done
```
