# 从随机初始化训练三轴平地 PPO

[#159](https://github.com/Mtrya/go2-stride/issues/159) 在原四向固定回放首次全过后，检查同一套本体观测与控制接口能否学会偏航及三轴组合。将 #152 的候选权重用于六条四向回放复核，记录同一运行环境中的实际评分。三轴训练独立随机初始化。 [四向候选与轨迹](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-stop-tracking-cpu)

## 配置与判据

使用锁定的 Genesis 1.5.0 和 MuJoCo 4.1.0，Ubuntu CPU、种子 1、128 并行环境、24 步展开、300 次更新，共采样 921,600 条转移。沿用三轴配方的连续指令分布，加入此前试过的支撑足滑移系数 0.5 和零指令平移误差尺度 0.025。训练采用三轴配方的默认 PPO 配置，每 100 次保存权重。 [基础配方](../../configs/flat-ground-scaled-all-axes.toml) · [固定回放定义与门槛](scaled-flat-ppo.md) · [实际运行](https://github.com/Mtrya/go2-stride/actions/runs/47342096742)

复跑时从 #152 发布页取 `policy-0030.pt`，SHA-256 为 `4e2a4a97db9749599bbdabdbf032ad31b4b99a8f7323c69b969759a31b5c1e41`。从本轮发布包取 `run.py`，在实验标签的仓库根目录运行。

```bash
git switch --detach scaled-flat-three-axis-cpu
scratch=$(mktemp -d)
uv run --locked --extra genesis python /path/to/run.py /path/to/policy-0030.pt "$scratch/result"
```

## 结果

训练循环约 1,559 s，记录 6 次摔倒或数值终止。日志中前进／后退分别有 95,300／99,185 步，左移／右移 96,625／99,100 步，左转／右转 72,200／78,715 步，组合 306,696 步，零指令 73,779 步。实际配置和训练日志均确认三轴组从随机初始化开始。

| 权重 | 完整路线 | 停步段 | 运动段 | 摔倒回放 |
| --- | ---: | ---: | ---: | ---: |
| #152 四向参考 | 6/6 | 14/14 | 8/8 | 0/6 |
| 三轴 100 | 0/10 | 22/22 | 0/12 | 0/10 |
| 三轴 200 | 0/10 | 22/22 | 0/12 | 0/10 |
| 三轴 300 | 0/10 | 22/22 | 0/12 | 0/10 |

从 CSV 独立复算了 36 条回放的各段评分。末权重在八条单方向和组合回放中的三轴速度中位数绝对值分别均低于 0.001 m/s、0.001 m/s 和 0.001 rad/s。末权重的固定后退段只有左前足出现一次完整摆动，其他足及其余单方向或组合回放均为零。 [配置、权重、轨迹和复核脚本](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-three-axis-cpu)

## 结论

这份配方在 128 环境、一个种子的 CPU 从零预算内未建立持续运动，尽管训练实际覆盖了组合及两向偏航。已有四向权重在同一运行中仍通过原评分。下一轮可用它检验加入偏航和组合后能否保留四向，同时用匹配的四向续训量化改用三轴分布的影响。本轮证据适用于该 CPU 预算，正式从零 GPU 对照与自然步态仍待验证。 [主工单 #126](https://github.com/Mtrya/go2-stride/issues/126)
