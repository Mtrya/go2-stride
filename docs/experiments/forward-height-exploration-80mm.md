# 80 mm 前视探索地形入口

[#297](https://github.com/Mtrya/go2-stride/issues/297) 为 [#277](https://github.com/Mtrya/go2-stride/issues/277) 提供实际可训练和复放的高地形。Genesis 配方需要显式设 `course_split = "exploration"`。MuJoCo 场景可选同名 split。训练入口保留开发组的 45 mm 台阶和 55 mm 障碍上限，且只接受开发或探索组。探索组从 x = 0.95 m 开始，最高级台阶每级上升 80 mm，四块离散障碍各高 80 mm，水平尺寸和位置仍按种子生成。

## 几何与探针

用 Genesis 实际生成的最高级参数和种子 `8589934603`（台阶）及 `8589934607`（障碍）生成对应的 MuJoCo 物理场景。首个踏面前后边缘为 0.950／1.190 m，首块障碍为 0.905／1.059 m，量取的顶面均为 0.080 m。对每个几何盒的内外边缘和中心采样，Genesis 的解析地面高与 MuJoCo 垂直射线结果相差不超过 2 µm。

在每条路线用相同的 54 个机身位置与航向采样。12 个航向对齐探针在双端的局部水平坐标换算误差不超过 4 µm，机身至地面的高度读数差不超过 0.04 µm。前视地形信息可能随布点和接近过程变化，因此另按物理首次足端碰撞限定可见帧，而不使用整条路线的命中数。 [Miki 等，前视采样与地形感知](https://arxiv.org/html/2201.08117#S5)

## 接触前窗口

以 [#299 的本体 Actor](https://github.com/Mtrya/go2-stride/releases/tag/left-turn-reference-windows-t4) 从对齐的站姿出发，先停 0.60 s，再执行 +0.50 m/s 前进。双端以 50 Hz 采集探针，地面高超过 1 µm 计为可见。Genesis 从控制步结束的碰撞报告读取足端球形碰撞体接触，MuJoCo 以 2 ms 物理步探测足端球形碰撞体接触。两端轨迹各自演进。

| 地形 | 仿真器 | 探针首见 | 足端首触 | 起步前可见帧 | 前进且首触前可见帧 |
| --- | --- | ---: | --- | ---: | ---: |
| 80 mm 台阶 | Genesis | 1.160 s | 2.200 s，左前足 | 0 | 52 |
| 80 mm 台阶 | MuJoCo | 1.200 s | 2.158 s，右前足 | 0 | 48 |
| 80 mm 障碍 | Genesis | 1.080 s | 2.120 s，右前足 | 0 | 52 |
| 80 mm 障碍 | MuJoCo | 1.120 s | 2.158 s，右前足 | 0 | 52 |

两条路线都在开始移动后提供约一秒的可见窗口，可用来比较同初态、同指令下前视输入对接触前动作的影响。此处用同一本体权重测量窗口，记录截至首触。

Colab CPU 使用 Genesis 1.5.0、MuJoCo 4.1.0。场景矩阵和既有 Genesis 开发课程回归共 16 项通过；训练入口用 4 个环境完成 2 次更新、写出 57 维前视 Actor 权重。 [几何、两端采样、足端首触和冒烟记录](https://github.com/Mtrya/go2-stride/releases/tag/forward-height-exploration-80mm)

## 复跑

检出 [执行源码](https://github.com/Mtrya/go2-stride/commit/b31b34771577de97dd981c2358a16d5109f020a5)，从发布包取 `probe.py`，从 #299 发布取得 `policy-entry-0100.pt`。脚本使用 Genesis 生成的种子创建对应 MuJoCo 场景。

```bash
recipe=configs/rough-terrain-forward-height-exploration.toml
uv run --locked --extra genesis python -m go2_stride.genesis.train \
  --device cpu --num-envs 4 --iterations 2 --config "$recipe" --output /tmp/forward-height-smoke
PYTHONPATH="$PWD/src:$PWD/tools" uv run --locked --extra genesis python \
  /path/to/probe.py "$recipe" /path/to/policy-entry-0100.pt /tmp/forward-height-approach
```

## 独立高度编码入口

[#342](https://github.com/Mtrya/go2-stride/issues/342) 为有前视探针的无历史 Actor 增加 `policy.forward_height_encoder_sizes`。空列表保留现有输入路径；例如 `[16, 8]` 将 12 个探针先映射成 8 维特征，再与 45 维本体输入拼接。复用同一个 Actor 的部署入口和完整原始观测归一化，编码器随 checkpoint 一起保存。

Colab CPU 核对了平地和台阶实扫、编码器梯度、旧权重加载及 MuJoCo 回放，共 15 个测试通过。4 个 Genesis 环境以 8 步展开做两次更新，编码器两份检查点间参数最大变化约 `7.78e-4`。第 2 次权重在 80 mm 探索课程的台阶场景完成 511 个有限 MuJoCo 控制步，未摔倒。下一轮由 [#277](https://github.com/Mtrya/go2-stride/issues/277) 比较同配方的从零训练和首触前遮蔽效果。

[冒烟权重与配置](https://github.com/Mtrya/go2-stride/releases/tag/forward-probe-encoder-smoke-cpu)可直接复跑。将资产中的 `encoder.toml` 解压，在固定源码根目录运行：

```bash
uv run --locked --extra genesis python -m go2_stride.genesis.train \
  --device cpu --num-envs 4 --rollout-steps 8 --iterations 2 \
  --config /path/to/encoder.toml --output /tmp/forward-encoder-smoke
```
