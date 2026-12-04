# 固定观测缩放下从零训练平地 PPO

[#126](https://github.com/Mtrya/go2-stride/issues/126) 延续按回合保持指令的四向 PPO。先验证同一个本体 Actor 能否从随机初始化走出前、后、左、右四个方向并停稳和再次起步，再检验加入偏航和组合指令后的三轴策略。历史运行在四个方向都有充足曝光，两个模拟器的确定性回放仍近似静止。 [历史对照](flat-ground-episode-held-ppo.md) · [观测缩放实现](https://github.com/Mtrya/go2-stride/pull/127)

## 配方

第一阶段与历史对照共用 12 s 指令保持、固定纵向 ±0.50 m/s、固定横向 ±0.25 m/s、0.50 rad 动作幅度、种子 1、1,024 环境、24 步 rollout 和 200 次更新的正式预算。每 50 次保存权重。新配方中，单轴纵向、单轴横向和零指令的抽样权重为 23:23:4。固定观测缩放采用 Genesis Go2 示例中的数量级，在线归一化关闭。Actor 和 Critic 的 MLP 隐层取 256／128／64，初始动作标准差为 0.8。线速度跟踪权重取 2.0，平方误差尺度为 0.12，偏航权重取 0.4。这套配方同时改变观测、网络、探索噪声和奖励，比较回答整套配方是否奏效。 [正式配方](../../configs/flat-ground-scaled-four-axis.toml) · [Genesis 示例](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/examples/locomotion/go2_train.py)

第一阶段最后一份权重通过六条 MuJoCo 回放后，启动器自动启动第二次从随机初始化开始的训练。第二阶段改为 2 s 指令保持，在纵向、横向、单轴转向、零指令和三轴组合之间采样，共运行 300 次更新。继承第一阶段的观测、网络、奖励和动作幅度。 [三轴配方](../../configs/flat-ground-scaled-all-axes.toml)

MuJoCo 评估每次都从默认站姿开始。四条单轴路线各做 1 s 站立、6 s 运动和 1 s 停步。另跑两段同向前进夹停步，以及右移停步后改为左移。第二阶段增加两个单轴偏航和两条三轴组合作为单独回放。每段后半的绝对误差中位数需满足有纵向指令时纵向 ≤0.15 m/s，零纵向分量和横向均 ≤0.10 m/s，偏航 ≤0.20 rad/s。零指令下的平移速度与绝对偏航速率中位数须分别 ≤0.08 m/s 和 ≤0.10 rad/s。运动段每只足必须至少出现两次完整摆动，摆动取两次触地之间至少两个连续无接触控制帧。每条回放须数值有限、完整且无摔倒。

## 复跑

在有 NVIDIA CUDA 的 Linux 环境中，从包含两份配方的项目版本执行。视频使用无头 EGL 和 FFmpeg。如机器只用于记录数值，启动器支持 `--no-video`。输出路径须尚不存在。

```bash
run=$(mktemp -d)
MUJOCO_GL=egl uv run --locked --extra genesis python tools/run_scaled_flat_ppo.py "$run/gpu"
```

CPU 预试验只跑首阶段，采用 128 个环境、24 步展开、200 次更新，共 614,400 条转移。它检验完整训练和评估路径，并提供早期行为证据。GPU 正式预算为每阶段 1,024 个环境。

```bash
run=$(mktemp -d)
MUJOCO_GL=egl uv run --locked --extra genesis python tools/run_scaled_flat_ppo.py "$run/cpu" \
  --device cpu --num-envs 128 --iterations 200 --four-only
```

## CPU 预试验结果

Ubuntu CPU 使用 Genesis 1.5.0、PyTorch 2.15.0+cu132 和 MuJoCo 4.1.0。训练在 676 s 内完成 200 次更新，累计 511 次摔倒或数值终止。实际前进、后退、左移、右移和停步分别采到 144,287、184,524、124,339、107,276 和 53,974 条转移。四份权重均未通过六条固定回放的门槛。 [运行与检查](https://github.com/Mtrya/go2-stride/actions/runs/47300119245)

| 更新次数 | 回放通过 | 摔倒回放 | 观察 |
| ---: | ---: | ---: | --- |
| 50 | 0/6 | 3/6 | 其余三条固定方向回放仍接近静止 |
| 100 | 0/6 | 0/6 | 四向目标轴中位数绝对值均低于 0.001 m/s |
| 150 | 0/6 | 0/6 | 四向目标轴中位数绝对值均低于 0.002 m/s |
| 200 | 0/6 | 6/6 | 所有回放在第一段零指令的 0.22 s 摔倒 |

第 100 次权重在四条固定运动回放中四足完整摆动均为零。第 150 次权重在前进的右后足记录到一次完整摆动，其余三足为零。第 200 次权重没有进入任何运动段。起始零指令录像可见机身下降和腿折叠，终止帧机身高 0.097 m，投影重力 z 为 −0.999。 [权重、配置、逐足轨迹和录像](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-cpu-pilot)

这次验证了训练、采样计数、存档和 MuJoCo 门槛。128 环境的预算下，新配方仍未建立四向步态和稳定停步。历史 T4 对照有八倍转移，且多个配方因素同时改变，现有证据无法判定观测缩放的独立作用或正式 GPU 配方的表现。正式 GPU 尚无结果。
