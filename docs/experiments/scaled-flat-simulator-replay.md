# 四向 PPO 权重的双模拟器复核

[#130](https://github.com/Mtrya/go2-stride/issues/130) 用发布的 CPU 权重在两个模拟器中复跑。原 MuJoCo 回放在第 100、150 次权重近似静止，第 200 次权重在零指令起步段摔倒。本轮检验这些行为在哪个模拟器发生，并对末期失稳配对复放关节目标。Dao 与 Fern 在 Go2 上用本体状态和动作比较动力学差异。本轮可以控制两端初态，直接记录对齐的关节目标和机身高度。 [原训练和 MuJoCo 回放](scaled-flat-ppo.md) · [Dao 与 Fern](https://arxiv.org/abs/2604.11090)

## 配置

使用 [#126 的 CPU 产物](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-cpu-pilot) 中第 100、150 和 200 次 PPO 更新的检查点。Ubuntu CPU 使用锁定的 Genesis 1.5.0 和 MuJoCo 4.1.0，Genesis 种子 1、足端摩擦倍率 1.0。两个模拟器共用检查点中的缩放、关节顺序、站姿、控制周期 20 ms、增益和动作幅度。四个运动回放各做 1 s 零指令、6 s 固定运动和 1 s 零指令，外加 8 s 零指令回放和 8 s 固定名义关节角对照。每条回放取确定性均值动作，采样在自动重置前。Genesis 使用本身的结束标记，MuJoCo 用外部躯干接触、姿态或数值异常结束。初态 Actor 输入逐项最大差低于 0.000001。

在每一帧固定当前本体观测，将零指令替换为四个运动方向，取两次推理的 12 个关节目标差的 RMS。该量描述当前 Actor 对指令的响应。另将第 200 次权重在零指令下给出的关节目标前缀送到另一端，沿用对应模拟器的原控制器。 [实跑 CI](https://github.com/Mtrya/go2-stride/actions/runs/47304530803)

```bash
weights=/path/to/scaled-flat-cpu-pilot/four-training
archive=/path/to/scaled-flat-simulator-replay
scratch=$(mktemp -d)
uv run --locked --extra genesis python "$archive/replay.py" "$weights" "$scratch/replay"
```

## 观察

下表取每个 6 s 运动段的后 3 s。速度列依次为前后轴、横轴，对应各自的固定单轴回放。

| 更新 | 模拟器 | 前进 | 后退 | 左移 | 右移 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 100 | Genesis | +0.00058 | −0.00057 | +0.00136 | +0.00046 |
| 100 | MuJoCo | +0.00067 | −0.00063 | +0.00073 | +0.00047 |
| 150 | Genesis | −0.00003 | +0.00007 | +0.00185 | −0.00027 |
| 150 | MuJoCo | −0.00007 | +0.00003 | +0.00188 | +0.00012 |
| 200 | Genesis | +0.00020 | +0.00004 | +0.00026 | −0.00048 |
| 200 | MuJoCo | 首段摔倒 | 首段摔倒 | 首段摔倒 | 首段摔倒 |

速度单位为 m/s。第 100 和 150 次四向回放在两端都走满 8 s，目标轴速度几乎为零。同状态换指令仍改变关节目标。第 150 次权重在两端四条运动回放中，各方向的关节目标差 RMS 中位数落在 0.056–0.157 rad。动作响应已存在，闭环持续位移仍未建立。

第 200 次权重在相同初态下给出的零指令关节目标偏离名义站姿 0.258 rad RMS。0.22 s 时，MuJoCo 机身高度降到约 0.097 m 并触发躯干接触。Genesis 同一时刻机身高度约 0.105 m，之后 8 s 回放未触发失败，零指令末帧机身高约 0.104 m。用任一端产生的固定关节目标前缀，前 11 个共同控制步的目标逐项一致，接收端仍出现约 7.3–7.4 mm 的高度差。Genesis 目标在 MuJoCo 同样于 0.22 s 触发躯干接触，MuJoCo 目标在 Genesis 到同一时刻仍未触发失败。固定名义关节角的对照在两端均走满 8 s，末帧高度分别为 0.249 m 和 0.241 m。

## 结论

这组权重对指令有可测的动作响应，当前训练预算仍未在 Genesis 建立持续四向运动。末期权重在训练模拟器本身已有明显蹲低，MuJoCo 的身体响应和终止判据让它在 0.22 s 失败。固定目标实验把这一段差异约束在模拟器动力学及终止条件，样本还无法进一步归因到某个物理参数。正式训练比较应同时保留固定指令的两端回放与低姿态诊断。 [逐帧产物与复跑脚本](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-simulator-replay) · [后续正式训练 #126](https://github.com/Mtrya/go2-stride/issues/126)
