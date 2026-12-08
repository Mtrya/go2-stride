# 前视联合训练首轮的验收与失败复核

## 问题

[#409](https://github.com/Mtrya/go2-stride/issues/409) 检验整合前视高程网格、CNN 编码、噪声课程和真崎岖地形指令后，能否交付满足固定 MuJoCo 验收的统一策略。依照 [#372](https://github.com/Mtrya/go2-stride/issues/372) 先用开发集判断是否有可冻结的候选。

## 配置

训练使用 [182b926](https://github.com/Mtrya/go2-stride/commit/182b92675607f07d5e999e13257f75bbc83fabff) 的 `configs/rough-terrain-perceptive-development.toml`，配方 LF SHA-256 为 `403e7d8aa34264b3ad79f822042a2dc255d616f0e7e98b0f992162f438576773`。Colab Tesla T4，种子 1，128 个环境，每次 24 步，共 1,500 次更新。[发布归档](https://github.com/Mtrya/go2-stride/releases/tag/go2-409-joint-training-v1) 包含 15 个检查点、有效配置、训练日志和五份原生开发集摘要。

[0aa7cf0](https://github.com/Mtrya/go2-stride/commit/0aa7cf075218098d731ea769872dcab75f891ca0) 的核验器独立读取发布权重和日志，复算了 4,608,000 条转移、21 条课程及三种高度噪声模式。第 1500 次权重 SHA-256 为 `ed3b099d66bf78436662e5e93d5380856bb4b0c5c1f45f0620da504df2303b71`。用同一检查点在 CPU 上通过官方 MuJoCo 4.1.0 WASM 复跑真实前视和遮蔽两组，匹配已发布的纯本体开发参考。

```sh
uv run --locked python tools/inspect_perceptive_run.py "$RUN" 1500 --expected-sha256 "$CHECKPOINT_SHA256"
uv run --locked python tools/eval_acceptance.py "$RUN/policy-1500.pt" dev-actual --split dev --no-video
uv run --locked python tools/eval_acceptance.py "$RUN/policy-1500.pt" dev-masked --split dev --no-video --flat-forward-height
uv run --locked python tools/compare_perceptive_acceptance.py dev-actual dev-masked dev-proprio comparison --require-full-suite
```

## 结果

生产评估中第 100、300 次各通过 1/17，只有站立通过。第 600、1000、1500 次均为 0/17。独立复跑中第 1500 次实际前视的全部 19 项判定与生产报告一致，实际前视和同权重遮蔽各为 0/17，纯本体参考为 7/17。第 1500 次平地站立的水平速度 RMS 为 0.581 m/s，评分窗内四足同时着地比例为零。[完整轨迹与复算](https://github.com/Mtrya/go2-stride/releases/tag/go2-409-joint-v1-independent-dev)

训练的坡面从第 601 次、连续起伏从第 760 次、碎块从第 764 次更新出现首次成功穿越。台阶和离散障碍全程分别记录 648、629 次失败，均无成功穿越。

## 失败时序

补跑的第 400 次检查点通过平地站立，水平速度 RMS 为 0.00118 m/s，四足同时着地 100%，零抬脚。第 500 次已退化为 0.23128 m/s、四足同时着地 2%、16 次抬脚。首次训练地形中途变指令见于第 509 次，因此站立退化在已有检查点上先于该样本出现。[第 400 和 500 次的原始轨迹](https://github.com/Mtrya/go2-stride/releases/tag/go2-409-joint-v1-stand-0400-0500)

固定开发路线中，左前足分别在 0.754 和 0.728 秒碰到第一级台阶和首块障碍。1.50–2.30 秒仍要求前进 0.45 m/s，实测前进速度 RMS 已降至 0.030 和 0.012 m/s。台阶回放没有非足部地形接触，障碍的首个非足部接触样本在 2.42 秒。两组都未清障。录像和逐步轨迹已交给 [#446](https://github.com/Mtrya/go2-stride/issues/446#issuecomment-7506449258)。[复核归档](https://github.com/Mtrya/go2-stride/releases/tag/go2-446-first-obstacle-independent)

用同一权重在首次碰撞后的第一个控制边界压平前视高度网格。切换前的速度、机身与足端轨迹逐行一致，台阶匹配 38 步，障碍匹配 37 步。遮蔽后机器人在台阶和障碍上的最大机身 x 仅分别增加 9.3 mm 和 1.6 mm，两条路线均未恢复持续前进或清障。该结果只约束此权重在两个开发场景接触后的响应。[配对轨迹与复算脚本](https://github.com/Mtrya/go2-stride/releases/tag/go2-446-post-contact-mask)

训练源码的中途变指令覆盖坡面、连续起伏和碎块，台阶和离散障碍使用独立的入场等待与偏移配置。回放显示这两条路线的前进受阻早于首次零速指令。后续优先对照首级难度与入场设置，再用首次成功穿越和独立平地站立检查比较配方。当前没有候选可冻结，预留集留待最终验证。
