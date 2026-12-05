# 平地前进的对角足接触时长奖励

[#319](https://github.com/Mtrya/go2-stride/issues/319) 检验连续接触时长奖励能否在第 300 次更新时形成对角交替。历史参照是 [#314 的第 300 次权重](https://github.com/Mtrya/go2-stride/releases/tag/sagittal-ppo-flat-gait-t4)，它在 +0.50 m/s 下以前后足交替为主。

原 T4 运行在取回完整结果前断开。从同一固定源码和种子在 Colab L4 重跑，使用 Genesis 1.5.0、PyTorch 2.15.0+cu132、1,024 个环境、每轮 24 步及 300 次镜像 PPO 更新，共 7,372,800 个实际仿真步。L4 与历史 T4 的首次采样指令计数逐项相同，首轮速度误差已有差异。表中给出跨设备、等更新步数的历史参照，单次结果只用于决定本配方是否达到扩训门槛。

## 配方与复跑

[训练源码](https://github.com/Mtrya/go2-stride/commit/dd83afaa6233635ed6f58c8c51655c4f11b96874) 保留原有 45 维本体 Actor 和通用对角接触奖励。平地、纯前进、指令至少 +0.30 m/s 时，把原来的额外单帧对角奖励和前后足支撑代价换成权重 0.55 的对角时长代价。同组比较当前累计支撑和离地时间，跨组互换支撑与离地时间再比较，每个绝对差在 140 ms 截断。配方用 [Zhu 等的式 D.1](https://raw.githubusercontent.com/mlresearch/v305/main/assets/zhu25a/zhu25a.pdf#page=17) 与 [Isaac Lab 的接触时长实现](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks/isaaclab_tasks/contrib/velocity/config/spot/mdp/rewards.py) 核对同步和错相目标。

下载并解压 [复现包](https://github.com/Mtrya/go2-stride/releases/download/diagonal-contact-time-ppo-l4/timing-reproduction.tar.gz)，令 `evidence` 指向其解压目录。从固定源码的仓库根目录执行下列命令。直接回放可改用[结果包](https://github.com/Mtrya/go2-stride/releases/download/diagonal-contact-time-ppo-l4/timing-evidence.tar.gz)中的 `training/policy-0300.pt`，SHA-256 为 `b65819ef40b95ea4f780376a37376d6e6769b0138cf3776ee022f823bc891dfd`。

```sh
uv sync --locked --no-install-project --extra genesis --python 3.13
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
export PYTHONPATH="$PWD/src:$PWD/tools:$evidence/screen"
.venv/bin/python -m go2_stride.genesis.train --device cuda --config "$evidence/timing.toml" --output timing-training
.venv/bin/python "$evidence/screen/screen.py" timing-training/policy-0300.pt timing-screen
.venv/bin/python "$evidence/render_forward.py" timing-training/policy-0300.pt timing-screen/flat timing-video
```

## 第 300 次 MuJoCo 回放

| 指标 | 历史 T4，原单帧奖励 | L4，接触时长代价 |
| --- | ---: | ---: |
| 6 s 前进的独占支撑帧，FL+RR／FR+RL／双前／双后 | 0／0／102／135 | 0／0／109／140 |
| 同组对角足落地间隔，中位数 | 两组各 80 ms | 两组各 80 ms |
| 对角足落地间隔占周期 | 两组各 44% | 两组各 44% |
| 双前／双后组内落地间隔，中位数 | 20／20 ms | 0／0 ms |
| 直行速度，中位数 | 0.580 m/s | 0.508 m/s |
| 四足支撑时的足球平面滑速，中位数，FL／FR／RL／RR | 77／76／43／38 mm/s | 129／127／44／44 mm/s |
| 平地路线／停步 | 6/10 · 22/22 | 3/10 · 22/22 |
| 有界开发路线／末段停步 | 10/10 · 10/10 | 9/10 · 9/10 |

L4 权重通过直行、前向组合与重起步，左右原地转和左右横移均未通过。45 mm 台阶在 6.92 s 四足清障后停稳。55 mm 障碍整段未摔倒、未出界，四足未能清障，末段也未停稳。独立从原始 CSV 重算平地各段，判定全部一致，数值最大偏差为 `1.2e-16`。 [8 s 足端视角录像](https://github.com/Mtrya/go2-stride/releases/download/diagonal-contact-time-ppo-l4/timing-forward.mp4) 的躯干和足端 CSV 与评估回放逐字节一致。

该次运行在相同更新预算内没有达到对角交替的扩训门槛。实际速度已接近指令，两组对角足仍接近半周期错开，双前与双后各自近乎同时落地。开发候选继续使用 #314 已发布的权重。主交付的双向原地转换脚另见 [#329](https://github.com/Mtrya/go2-stride/issues/329)。
