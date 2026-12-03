# 平地行走权重的单轴指令复核

## 问题与判据

[Issue #32](https://github.com/Mtrya/go2-stride/issues/32) 用已发布的平地行走策略分开检查六个方向。默认平地序列包含前进单轴和三轴组合，发布回放中的反向组合也包含横移和转向。把各轴分别输入，可以为 [GPU 训练 #26](https://github.com/Mtrya/go2-stride/issues/26) 和 [独立验收 #27](https://github.com/Mtrya/go2-stride/issues/27) 定位薄弱方向。

每次从同一站姿运行 1 s 零指令、3 s 单轴指令和 1 s 零指令。各方向使用对应指令界限的一半。统计指令段后半程三个轴的实测中位数，同时记录摔倒情况和停步段的残余速度。

## 运行配置

使用 [平地 Release](https://github.com/Mtrya/go2-stride/releases/tag/flat-ground-walking) 内的 `retain-forward/policy-0200.pt`。权重 SHA-256 为 `21bfb6907ee2648da1e648cba7e119a5ca0e667096d4ceea660f27dda5c13e69`。平地使用仓库固定版本的 Menagerie 模型，控制周期 20 ms。Ubuntu CI 使用 Python 3.13.18、MuJoCo 4.1.0 和 PyTorch 2.15.0+cu132 的 CPU 推理。从 [`b999f43`](https://github.com/Mtrya/go2-stride/commit/b999f435b7a341d5209b633e0b1ae79df9488961) 和 PR #33 工具提交复跑。 [CI](https://github.com/Mtrya/go2-stride/actions/runs/47092608556)

在包含工具的工作副本运行下列命令。

```bash
run_dir=$(mktemp -d)
gh release download flat-ground-walking --repo Mtrya/go2-stride \
  --pattern flat-ground-walking.tar.gz --dir "$run_dir"
tar -xzf "$run_dir/flat-ground-walking.tar.gz" -C "$run_dir"
weight="$run_dir/retain-forward/policy-0200.pt"
printf '%s  %s\n' \
  21bfb6907ee2648da1e648cba7e119a5ca0e667096d4ceea660f27dda5c13e69 "$weight" |
  sha256sum -c -
OMP_NUM_THREADS=1 uv run --locked python tools/probe_flat_axes.py "$weight" "$run_dir/probe"
```

## 结果

六次均完成 250 步、5 s，摔倒数为 0。逐步 CSV 确认了各次前 50 步完全一致，并可独立重算指令后半程的 75 个采样点。速度三元组依次为前向 m/s、横向 m/s、转向 rad/s。

| 方向 | 指令 | 实测中位数 |
| --- | --- | --- |
| 前进 | (0.5, 0, 0) | (0.5057, 0.0287, −0.0040) |
| 后退 | (−0.5, 0, 0) | (−0.0207, 0.0278, 0.0139) |
| 左移 | (0, 0.25, 0) | (0.1127, 0.1263, −0.0483) |
| 右移 | (0, −0.25, 0) | (0.0588, −0.0596, −0.0123) |
| 左转 | (0, 0, 0.75) | (0.1031, 0.0555, 0.5326) |
| 右转 | (0, 0, −0.75) | (0.0706, −0.0060, −0.5968) |

前进接近给定值。后退实测幅值约为给定值的 4%，所以弱后退也可以在单轴中重现。两种横移都伴随正向运动，左移的幅值比右移更接近各自的给定值。两个转向都跟随给定符号，但同时有 0.071–0.103 m/s 的前向中位速度。停步轮次的末 25 点中位数绝对值最高为前向 0.0194 m/s、横向 0.0378 m/s 和转向 0.0530 rad/s。 [完整速度 CSV 与摘要](https://github.com/Mtrya/go2-stride/releases/tag/flat-walking-single-axis-probe)

## 结论

对这份权重，独立后退和右移是幅值跟踪最弱的方向，横移与原地转向还会带来向前偏移。下一版可以用同一诊断比较这些分量，并结合正式验收的组合指令、复杂地形和步态录像判断。此复核覆盖同一平地模型上的六个固定幅值。
