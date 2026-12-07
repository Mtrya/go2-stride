# 高程扰动与地形入场相位

[Issue #408](https://github.com/Mtrya/go2-stride/issues/408) 检验训练期高程扰动和入场随机化一起使用时，能否缓解策略对固定等待时间的依赖。完整视野下的通过率衡量正常地形能力，短时遮挡下的通过率衡量输入退化时的稳定性。两种训练改动构成同一处理组。若联合处理有效，仍需分组试验才能估计各自的贡献。

## 运行配置

两组均使用 [地形指令对照第 100 次更新权重](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-terrain-commands)。源文件是 `perception-terrain-command-results.tar.gz` 内的 `perception-terrain-command-control/policy-0100.pt`，SHA-256 为 `852a387c94ce5d8094fe238e6a59f0a5874caebc894269b337437d8163987e94`。同档案中的 `full-speed-perceptive-terrain-command-control.toml` 提供配置。启动器在两组同时移除这个历史配方中当前分支不可用的三个字段。这样可以在同一代码上重跑两组。

正式运行使用种子 1 和 2，每支 128 个环境、24 步展开、150 次更新。处理组用 50 次更新逐步增大高程扰动，实现参考 [Miki 等的三档测量扰动](https://arxiv.org/html/2201.08117)。名义和偏移组采用 10 mm 高度标准差，偏移组额外使用 80 mm 整网格位置标准差，严重失真组使用 120 mm 独立高度噪声。台阶、障碍、崎岖和碎块地图每回合选取 0–0.9 s 等待和 ±0.10 m 起点偏移。开发地形入口距默认机身起点 0.65 m。训练器在场景创建前拒绝可能让机身直接从入口或地形内起步的最大偏移量。

运行需要已可用的 CUDA、Genesis 和 MuJoCo。去掉 `--execute` 可只生成两份训练配置并检查续训兼容性。

```sh
uv run --locked --extra genesis python -m tools.run_terrain_noise_pair \
  path/to/full-speed-perceptive-terrain-command-control.toml \
  path/to/perception-terrain-command-control/policy-0100.pt \
  outputs/terrain-noise-pair --execute
```

启动器先检查 8 次更新的训练日志是否出现非零扰动，再回放起始权重并跑两组正式训练。各末权重用固定开发场景测试 120 mm 台阶、最高参数为 125 mm 的离散障碍、连续崎岖和碎块路。每个场景都回放 0、0.3、0.6、0.9 s 四种等待，以及完整视野、0.12 s 和 0.30 s 短时遮挡。遮挡从开始前进后 0.6 s 起，以机身正下方的测量值填充整个网格。

完成路线且全程有限、无摔倒时计为通过，台阶和离散障碍还要求四足球体后缘越过最后一阶或最后一个障碍。每个训练种子必须有 48 对完整记录。汇总按地形、等待时长和遮挡时长报告各组通过数与独有通过数。逐条保存机身和足端 CSV、实际遮挡帧数、配对分支前的帧数，以及 0.6 s 等待障碍回放视频。提前摔倒的分支仍计为该计划条件的失败，汇总也单独统计各组未经历完整遮挡的情况。

## 已发布基线复核

- 复核 [地形指令对照的 24 条 120 mm 台阶回放](https://github.com/Mtrya/go2-stride/releases/download/go2-perceptive-terrain-commands/perception-terrain-command-local-evidence.tar.gz) 的位置和足端 CSV。按场景的路线宽度检查机身是否抵达终点。按每个时刻最靠后的足球后缘计算四足清阶，足球半径为 22 mm。对照与混合指令组分别有 11/12 和 6/12 条完成路线、四足清阶且全程无摔倒。两组各有一次通过途中停稳判据，均发生在踏面 280 mm、6.9 s 开始停步且使用第 100 次更新权重时。对照过阶后摔倒，混合指令组留在台阶上。该证据支持在后续对照中分别报告到达、四足清阶和整段稳定性。
- 复核 [两个主机的 125 mm 参数障碍回放](https://github.com/Mtrya/go2-stride/releases/download/go2-perceptive-125mm-obstacles/perception-125-cross-host-audit.tar.gz) 的 880 个同指令采样。XML 中最高碰撞块实际为 120.7 mm。两条回放都在 1.686 s 由左前足首碰，首碰前各位置分量的最大差异约为 0.030 µm，前向位置差于 11.22 s 首次超过 10 mm。只有原主机完整清障，另一主机最远到 1.871 m，路线终点为 2.65 m。这支持将结论限制在实际几何和已验证的平台，并用多种等待时间检验鲁棒性。

## 结果

两组配置已通过公开权重的续训兼容性检查。随机化处理组尚无配对训练结果。
