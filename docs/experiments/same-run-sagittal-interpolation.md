# 同一次镜像 PPO 训练中的固定权重插值

[#324](https://github.com/Mtrya/go2-stride/issues/324) 比较 [#314](sagittal-ppo-flat-gait.md) 同一训练轨迹的第 500 和第 1,000 次权重。前者通过双向原地转，后者通过反向组合且直行的对角落地差更小。两者均通过全部开发地形及停步。本轮用共享参数轨迹做小规模候选筛查，再用 MuJoCo 闭环判定各项能力。 [早期跨阶段对照 #205](terrain-flat-actor-interpolation.md) · [参数平均背景](https://proceedings.mlr.press/v162/wortsman22a.html)

把第 500 次的 Actor 首层换算到第 1,000 次的输入归一化坐标，后续层直接参与插值。用 #322 的 700 个实测原地转和停步观测检查换算，动作最大绝对差为 4.47×10⁻⁷。每个比例导出一个普通 45 维 Actor，采用第 1,000 次的归一化和 Critic。Colab CPU、MuJoCo 4.1.0，用同一站稳起点与十条平地固定路线回放。

| 第 1,000 次参数比例 | 平地路线 | 平地停步 | 原地左转／右转 | 反向组合 | 中速直行对角落足差 |
| ---: | ---: | ---: | --- | --- | --- |
| 25% | 9/10 | 22/22 | 通过／通过 | 未通过 | 80／60 ms |
| 31.25% | 9/10 | 22/22 | 通过／未通过 | 通过 | 70／60 ms |
| 37.5% | 9/10 | 22/22 | 通过／未通过 | 通过 | 70／70 ms |
| 50% | 8/10 | 22/22 | 未通过／未通过 | 通过 | 70／70 ms |
| 75% | 8/10 | 22/22 | 未通过／未通过 | 通过 | 60／60 ms |

先检查 25%、50%、75%。25% 版本的反向组合左后足只有 1 次摆动，50% 版本的反向组合通过但双向原地转都掉线。25% 与 50% 之间再取 37.5%，并检查 25% 与 37.5% 之间的 31.25%。两份边界版本的反向组合复现了四足换步，原地右转的右后足分别只有 0、1 次完整摆动。最高通过数为 9/10，五份均未触发后续开发地形回归。这个筛查把下一轮的考察重点留在原地转后足的持续换步与前进时序。 [五份权重、轨迹与脚本](https://github.com/Mtrya/go2-stride/releases/tag/same-run-sagittal-interpolation-cpu)

## 复跑

检出 [执行源码](https://github.com/Mtrya/go2-stride/commit/a67dbaceef18c763df54912ab914bd0f47f6bb7c)。输入为 [#314 发布](https://github.com/Mtrya/go2-stride/releases/tag/sagittal-ppo-flat-gait-t4) 的 `policy-0500.pt`、`policy-1000.pt` 和 `evaluation-tools/forward_phase.py`，以及 [#322 发布](https://github.com/Mtrya/go2-stride/releases/tag/bidirectional-yaw-prefix-review) 的 `results`。先跑发布包的 `interpolate.py`，追加检查用各自包中的脚本。

```bash
PYTHONPATH="$PWD/src:$PWD/tools:/path/to/evaluation-tools" uv run --locked python \
  /path/to/interpolate.py /path/to/weights /path/to/prefix/results /tmp/sagittal-interpolation
```
