# 前视探针相对高度缩放

[#143](https://github.com/Mtrya/go2-stride/issues/143) 检查把前视探针的同帧差分放大，能否让续训后的 Actor 在第一次碰到障碍前调整足端。先前的实测显示，原 12 mm 障碍在探针产生约 11.5 mm 的局部差异，原权重的关节目标变化很小。Miki 等的研究将高度样本单独编码后和本体输入融合。本次只改变高度编码的差分尺度。 [原尺度诊断](forward-probe-scale.md) · [Miki 等，补充材料 S6](https://arxiv.org/html/2201.08117)

## 配对设置

对每帧探针向量保留均值，围绕均值的偏差乘 1 或 4。两端使用同一编码，平地的共同高度不变。系数由 `policy.forward_height_contrast_scale` 写进策略配置，历史检查点按 1 载入。两组从 #31 的同一份六帧本体滑窗权重初始化，新输入列初始为零。训练使用 Ubuntu CPU、Genesis 1.5.0、PyTorch 2.15.0+cu132、种子 1、32 环境、24 步展开和 50 次 PPO 更新，每组 38,400 条转移，初始及最大学习率均为 0.00005。 [源权重和原始场景](https://github.com/Mtrya/go2-stride/releases/tag/forward-height-gpu-comparison) · [实跑作业](https://github.com/Mtrya/go2-stride/actions/runs/47319577944)

MuJoCo 4.1.0 复用原版和向前延长 0.20 m 的 12 mm 开发障碍。从相同站姿先停 0.6 s，再前进 6.4 s，最后停 1 s。每份权重分别保留实际探针和把探针替换为平地读数，物理地形保持一致。同状态动作差固定本体输入、历史和上一动作，只遮蔽当前探针。闭环前足差取开始前进后、两条匹配回放中较早的首次物理碰撞之前。归档含数值回放和两份训练配置。

```bash
archive=/path/to/forward-height-contrast
source=/path/to/forward-height-gpu-comparison/training/window-source.pt
scratch=$(mktemp -d)
cp -R "$archive/scenes" "$scratch/"
cp "$archive/height.toml" "$scratch/"
cp "$source" "$scratch/window-source.pt"
uv run --locked --extra genesis python "$archive/run.py" "$scratch" "$scratch/result"
```

## 结果

两组完成全预算。下表同状态关节差取 12 个关节目标的 RMS，再取首触前最大值。前足差是有／无前视比较中两只前足相对机身的最大竖直位移差。

| 差分系数 | 场景 | 首触，有／无前视 | 最大关节目标差 | 最大前足竖直差 | 四足越过末障碍，有／无前视 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 原版 | 1.082／1.082 s | 14.0 µrad | 0.064 mm | 无／无 |
| 1 | 延长 | 1.380／1.380 s | 13.4 µrad | 0.046 mm | 无／无 |
| 4 | 原版 | 0.806／0.806 s | 9.9 µrad | 0.946 mm | 3.380／3.380 s |
| 4 | 延长 | 1.092／1.092 s | 13.8 µrad | 0.075 mm | 3.680／3.680 s |

系数 4 的两条路线都在四足完全越过末障碍前离开侧界。原版在 2.54 s 离界，延长版在 2.64 s 离界，遮蔽前后时间在控制周期分辨率内相同。两个系数的全部八条障碍回放都未摔倒，也均未通过整条路线。在本次可匹配的接触前窗口，遮蔽没有改变已观测到的前足落脚时刻。

在单种子和当前预算下，放大差分未增加同状态的关节目标响应。系数 4 权重比系数 1 走得更远，但遮蔽后仍在相同时间清障和离界。该差异无法归因到回放时的前视观测，当前不足以支持扩大训练预算或修改主交付策略。保留可配置编码供后续配对，默认仍为原始高度。 [训练产物与逐帧回放](https://github.com/Mtrya/go2-stride/releases/tag/forward-height-contrast-cpu) · [探索 #10](https://github.com/Mtrya/go2-stride/issues/10)
