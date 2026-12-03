# 用本体历史建立接触前配对回放的基线

[Issue #30](https://github.com/Mtrya/go2-stride/issues/30) 建立探索二的本体对照。先从同一份能行走的策略出发，在同一环境配置、同一随机种子及同一训练预算下分别续训逐帧 MLP 与 6 帧本体滑窗。用两组结果确认策略能否走到台阶和障碍，并比较首次接触前，与同初姿、同指令的平地回放之间是否出现足端轨迹差异。

HIM 从连续的本体观测估计机身线速度及隐式稳定性表征。前者用训练时的真值监督，后者通过对比学习与下一时刻观测的表征对齐，再与当前帧一起进入 Actor。这里复用现有滑窗 MLP，由 PPO 直接利用历史，不设速度估计头或隐式对比目标。它保留了 HIM 依靠已观测到的本体信号、无前视输入的对照条件，用于衡量同一策略在发现接触以前的变化。 [HIM 第 3.2 和 3.3 节](https://arxiv.org/html/2312.11460v3)

## 运行设置

源权重为 T4 常速课程的 `training/constant/policy-0200.pt`，SHA-256 为 `0f66a8a8afedddf65593a5dd7697a566835fe0fc83514e164985c27b5d32a825`。滑窗保留当前帧及其前五帧（控制周期 20 ms），第一层复制逐帧模型对应当前帧的权重，历史列从零开始，再由梯度更新。两组均从同一 Critic 和动作分布初始化。原有 8 帧对照使用的窄层宽与检查点格式继续可用。 [T4 归档](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-t4-pilot)

从下列命令启动 CPU 训练。两组各运行 32 个环境、100 次 PPO 更新、每轮 24 步，共 76,800 条转移。使用种子 1，初始学习率和上限均设为 0.00005，每 25 次更新均按同一规则评估。

```bash
run=/path/to/rough-terrain-t4-pilot
scratch=$(mktemp -d)
source="$run/training/constant/policy-0200.pt"
cfg="$scratch/training.toml"
cp configs/rough-terrain-curriculum.toml "$cfg"
cat >> "$cfg" <<'EOF'

[training]
checkpoint_every = 25

[ppo]
learning_rate = 0.00005
max_learning_rate = 0.00005
EOF
for arm in mlp window; do
  set --
  if [ "$arm" = window ]; then
    set -- --actor-history window --history-size 6 --init-window-from-mlp
  fi
  uv run --locked --extra genesis go2-genesis-train --device cpu --seed 1 \
    --num-envs 32 --rollout-steps 24 --iterations 100 --config "$cfg" \
    --init-policy "$source" --output "$scratch/$arm" "$@"
done
```

评估使用同一档案的 `mujoco/cross.json`，依次给出 0.6 s 零指令、6.4 s 前向 0.5 m/s、1 s 零指令。按归档种子和参数复建两个开发台阶和两个开发障碍。台阶以机身在路线内到终点且无摔倒为通过，障碍另要求四足完整越过末块。分母是每类两个固定场景。成对轨迹只比较首次与任意生成地形碰撞前的控制采样。 [生成地形与配对回放命令](../../tools/README.md#compare-foot-motion-before-obstacle-contact)

## 结果

两组均在 Ubuntu CPU 跑满 100 次更新，使用 Genesis 1.5.0、PyTorch 2.15.0+cu132 与 MuJoCo 4.1.0。 [实训代码](https://github.com/Mtrya/go2-stride/commit/ef1831e143cf977bfd9dee70ceddb8016b3ad365) · [CI](https://github.com/Mtrya/go2-stride/actions/runs/47096608089)

| 策略 | 12 mm 台阶 | 25 mm 台阶 | 12 mm 障碍 | 30 mm 障碍 |
| --- | --- | --- | --- | --- |
| T4 源权重 | 通过 | 越线后摔倒 | 通过 | 清障，先越出侧边界 |
| 续训 MLP，100 次 | 越线后摔倒 | 摔倒 | 清障，先越出侧边界 | 清障，先越出侧边界 |
| 本体滑窗，100 次 | 通过 | 越线后摔倒 | 3.64 s 清障，先越出侧边界 | 3.76 s 清障，先越出侧边界 |

第 100 次滑窗的台阶通过率为 1/2，障碍通过率为 0/2。两条障碍回放分别在 2.80 s 和 2.44 s 越出侧边界，两个案例均运行到结束。四次评估中，滑窗在第 25、50、75、100 次均通过 12 mm 台阶，MLP 在第 25、75 次通过。续训后各检查点均未通过完整障碍路线。

第 100 次滑窗在两条台阶与两条障碍上的首次接触依次为 1.052、1.046、0.778 和 0.766 s，配对足端记录依次为 208、208、152 和 152 行，接触前的三轴坐标差均为零。这个小规模试验建立了可实际走到地形并触发接触的本体基线。样本只覆盖一个训练种子和四个开发场景，前视输入的作用要在匹配的对照实验中测量。后续若改变训练预算或出生条件，应在前视组和本体组同步复跑。 [GPU 前视对照 #31](https://github.com/Mtrya/go2-stride/issues/31)

归档提供两组第 25、100 次权重与配对轨迹、全部检查点评估摘要、训练日志和场景参数。第 100 次滑窗权重位于 `window/policy-0100.pt`，SHA-256 为 `81b8e5816ee45b6b7a145f3ebcc40dd3ed7a696d68cfdf6eb1df839909763d2b`。 [本体历史基线归档](https://github.com/Mtrya/go2-stride/releases/tag/proprioceptive-history-control-cpu)
