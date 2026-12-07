# 高程扰动与地形入场相位

[Issue #408](https://github.com/Mtrya/go2-stride/issues/408) 检验训练期高程扰动和入场随机化一起使用时，能否缓解策略对固定等待时间的依赖。完整视野下的通过率衡量正常地形能力，短时遮挡下的通过率衡量输入退化时的稳定性。两种训练改动构成同一处理组。若联合处理有效，仍需分组试验才能估计各自的贡献。

## 运行配置

两组均使用 [地形指令对照第 100 次更新权重](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-terrain-commands)。源文件是 `perception-terrain-command-results.tar.gz` 内的 `perception-terrain-command-control/policy-0100.pt`，SHA-256 为 `852a387c94ce5d8094fe238e6a59f0a5874caebc894269b337437d8163987e94`。同档案中的 `full-speed-perceptive-terrain-command-control.toml` 提供配置。启动器在两组同时移除这个历史配方中当前分支不可用的三个字段。这样可以在同一代码上重跑两组。

正式运行使用种子 1 和 2，每支 128 个环境、24 步展开、150 次更新。处理组用 50 次更新逐步增大高程扰动，实现参考 [Miki 等的三档测量扰动](https://arxiv.org/html/2201.08117)。名义和偏移组采用 10 mm 高度标准差，偏移组额外使用 80 mm 整网格位置标准差，严重失真组使用 120 mm 独立高度噪声。台阶、障碍、崎岖和碎块地图每回合选取 0–0.9 s 等待和 ±0.10 m 起点偏移。

运行需要已可用的本机 CUDA、Genesis 和 MuJoCo。去掉 `--execute` 可只生成两份训练配置并检查续训兼容性。

```sh
uv run --locked --extra genesis python -m tools.run_terrain_noise_pair \
  path/to/full-speed-perceptive-terrain-command-control.toml \
  path/to/perception-terrain-command-control/policy-0100.pt \
  outputs/terrain-noise-pair --execute
```

启动器先检查 8 次更新的训练日志是否出现非零扰动，再回放起始权重并跑两组正式训练。各末权重用固定开发场景测试 120 mm 台阶、最高参数为 125 mm 的离散障碍、连续崎岖和碎块路。每个场景都回放 0、0.3、0.6、0.9 s 四种等待，以及完整视野、0.12 s 和 0.30 s 短时遮挡。遮挡从开始前进后 0.6 s 起，以机身正下方的测量值填充整个网格。

完成路线且全程有限、无摔倒时计为通过。比较同一场景、等待和遮挡条件下两组通过数及独有通过数。逐条保存机身和足端 CSV、实际遮挡帧数、配对分支前的帧数，以及 0.6 s 等待障碍回放视频。提前摔倒的分支仍计为该计划条件的失败，利用 `mask_delivered` 区分提前终止与完整遮挡。

## 结果与结论

已用发布权重生成并校验两组配置。训练和回放结果待本机运行，当前证据仅支持配置与初始权重兼容。
