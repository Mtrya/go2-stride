# 窄脊顶面接触与足端移动

[#433](https://github.com/Mtrya/go2-stride/issues/433) 检查同起点的顶面滑移代价能否改善落脚质量，同时保住界内全清。先用既有权重检查诊断指标。续训对照以首次四足全清时间、界内通过、顶面接触时间、同足同块重复段、球心水平累计位移和均方根速度共同判断。摔倒、出界及全清失败单独报告。

## 运行配置

复用已发布的 [700 次姿态放宽支](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-grid-130-starthold)、[900 次无侧界代价续训](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-lane-432) 和 [1200 次无侧界代价续训](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-extend-1200)。权重 SHA-256 和逐组原生与 CPU 结果在下方归档的 `433-top-motion-comparison.json`。700、900 次使用原 [mixed-115 回放](https://github.com/Mtrya/go2-stride/releases/tag/go2-mixed115-foot-contact-reference) 的逐帧 CSV。1200 次使用各自正式归档的 mixed-115、mixed-125、uniform-130 开发场景，0.60 s 静止后保持 17.0 s 的 0.50 或 0.75 m/s 前进，跌倒则提前停止。三份权重均使用真实前视输入。评估物理引擎为官方 MuJoCo 4.1.0 WebAssembly 单线程 CPU，策略与评分调用仓库的 Python 实现。

从对应训练归档取权重与场景目录。在有原生 MuJoCo 4.1.0 的环境中，分别替换速度和输出目录运行下列命令。要重现本批 CPU 数值，使用诊断归档中的 `run_foot_placement.py`、`run_flat.py`、`flat-worker.mjs` 和官方 `@mujoco/mujoco@4.1.0` 包。三个适配文件和包解压后的 `package` 目录同级放置。

```bash
uv sync --locked
uv run --locked python tools/eval_obstacle_foot_placement.py \
  "$checkpoint" "$terrain_dir" "$output" --speed 0.50

uv run --locked python "$archive/run_foot_placement.py" \
  "$PWD/src" "$PWD/.venv/lib/python3.13/site-packages" "$PWD" \
  "$checkpoint" "$output" "$terrain_dir" --speed 0.50
```

取碰撞距离不大于零、由障碍指向足球的接触法线 z 分量至少 0.9 的采样。同一足与同一块障碍在相邻 20 ms 采样均满足条件，才计算该间隔内球心的水平速度。对这些间隔累加 `速度平方 × 0.02 s`，再除以间隔时长之和、开平方得到均方根速度。没有符合条件的间隔时，均方根记录为缺失。球心移动可能包含滚动。Genesis 的处理组以竖直支撑力和球底距顶面的几何窗口识别接触，MuJoCo 诊断以接触法线识别，两者的测量窗口可能不同。用接触门控的世界坐标足速平方作为代价可见 Gangapurwala 等人的表 I，本对照把该量限定到连续顶面接触。 [论文](https://robots.ox.ac.uk/~mfallon/publications/2021ICRA_gangapurwala.pdf#page=4)

## 已发布权重的回放

mixed-115 使用相同场景和时间表。

| 速度 | 更新次数 | CPU 界内全清 | 重复接触段 | 球心水平累计位移（m） | 球心水平速度 RMS（m/s） |
| --- | ---: | --- | ---: | ---: | ---: |
| 0.50 | 700 | 是 | 10 | 0.963 | 0.307 |
| 0.50 | 900 | 是 | 6 | 1.183 | 0.361 |
| 0.50 | 1200 | 是 | 11 | 1.075 | 0.323 |
| 0.75 | 700 | 是 | 10 | 0.985 | 0.446 |
| 0.75 | 900 | 是 | 4 | 0.326 | 0.299 |
| 0.75 | 1200 | 否 | 15 | 1.050 | 0.382 |

700 次 0.50 m/s 的原生回放摔倒。1200 次 0.75 m/s 的原生回放在界内通过，CPU 回放先出界，随后在 10.90 s 四足全清。具体足端统计用于同一物理环境内的诊断。

| 1200 次场景 | 速度 | CPU 界内全清 | 原生界内通过 | 重复接触段 | 球心水平速度 RMS（m/s） |
| --- | ---: | --- | --- | ---: | ---: |
| mixed-125 | 0.50 | 是 | 是 | 15 | 0.305 |
| mixed-125 | 0.75 | 是 | 是 | 8 | 0.387 |
| uniform-130 | 0.50 | 否 | 否 | 17 | 0.254 |
| uniform-130 | 0.75 | 否 | 否 | 0 | 缺失 |

uniform-130 的 0.75 m/s 在约 1.62 s 摔倒，未记录到顶面接触。0.50 m/s 路线未完成，足端移动速度仍低于两条通过的 mixed-125 回放。降低这项速度的价值需要通过配对试验中的界内通过和清障时间确认。

[六条新增回放、24 份 CSV、对比表和核验代码](https://github.com/Mtrya/go2-stride/releases/tag/go2-obstacle-top-motion-reference)

## 接触点切向速度

在同一命令加上 `--contact-point-velocity`，可在 `top-contacts.csv` 多记录一列接触点
瞬时切向速度。用独立的 MuJoCo 数据副本，从球心线速度与角速度算出接触点速度，
再投影到接触面的两个切向。摘要只对相邻两步保持同足同顶面接触的间隔汇总，
取各间隔末端的值计算 RMS。原球心指标仍可对应 Genesis 的奖励。两条已发布的
0.50 m/s 参照上，接触点 RMS 比同帧球心水平速度 RMS 高约 6%。滑速较低的
uniform-130 仍未界内全清。 [核验轨迹与复算](https://github.com/Mtrya/go2-stride/releases/tag/go2-433-contact-point-slip)

## 逐块进展与滑速覆盖

复用同一 1200 次权重在 0.50 m/s 的 mixed-125 和 uniform-130 轨迹。每块以四只足球的后缘都越过障碍远缘为清障，统计截止于机身首次出界之前。mixed-125 在 11.18 s 清完六块，13.60 s 出界。uniform-130 在 4.00 s 清完第一块，4.70 s 出界，当时第二块还没有四足全清。

mixed-125 的 563 个连续顶面接触间隔覆盖六块，均发生在首次出界前。uniform-130 的 332 个间隔只覆盖前三块，其中 213 个发生在首次出界之后。出界前，第一、二块的切向滑速 RMS 分别为 0.148、0.110 m/s，第三块为 0.582 m/s（10 个间隔）。这两条路线的全程 RMS 混合了不同的进展和接触窗口。续训对照可同时报告界内逐块全清、覆盖量与滑速，将出界后的读数单列。 [原始轨迹与复算脚本](https://github.com/Mtrya/go2-stride/releases/tag/go2-433-obstacle-progress)

## 同预算续训对照

从同一个 700 次起点、种子 1 续训。每组使用 1024 个环境、24 步展开、200 次更新，合计 4,915,200 条原始转移。两组配置唯一差异是处理组的 `obstacle_top_slip = 0.10`。用同一原生 MuJoCo 环境比较两份最终权重，先看 mixed-115 和 mixed-125 的两档速度，再看 uniform-130 和固定 #372 开发集。预留地形留到最终验收。两组 CUDA 结果仍待交付。

两组都记录累计的障碍环境控制步、顶面支撑足步、连续同足同顶面间隔、对应的球心水平速度平方和实际扣减。对照组的扣减为零，其余覆盖计数仍会记录。按相邻日志行差分可得到单次更新的计数。先检查短跑能否写出这些字段，正式运行再以命中量和实际扣减解释效果。短跑中机器人可能尚未碰到障碍。

```bash
uv sync --locked --extra genesis
for arm in control top-slip; do
  recipe="configs/obstacle-foot-placement-$arm.toml"
  out="runs/433-$arm"
  uv run --locked python tools/check_init_policy.py "$recipe" "$checkpoint"
  uv run --locked --extra genesis go2-genesis-train --device cuda \
    --config "$recipe" --init-policy "$checkpoint" --iterations 2 --output "$out-smoke"
  uv run --locked --extra genesis go2-genesis-train --device cuda \
    --config "$recipe" --init-policy "$checkpoint" --output "$out"
  uv run --locked python tools/eval_acceptance.py "$out/policy-0200.pt" \
    "$out-dev" --split dev --no-video
done
```
