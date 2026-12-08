# 高速转弯的横向速度过冲

[#434](https://github.com/Mtrya/go2-stride/issues/434) 检查纯本体和前视策略在直跑切入转弯后，横向误差来自偏航时的漂移、横移指令响应过量，还是两者耦合。

## 开发集基线

[#372](https://github.com/Mtrya/go2-stride/issues/372) 的 `speed-change` 用例先以 1.6 m/s 直跑 2 s，再保持前向指令并连续 2 s 给出横移 −0.30 m/s 和偏航 +0.90 rad/s。转弯后半程的横向 RMSE 门槛是 0.130 m/s。三份权重均通过 `running-stop`，也均只因这个横向门槛未通过 `speed-change`。

| 发布权重 | 横向 RMSE | 计分窗实测平均横向速度 |
| --- | ---: | ---: |
| 纯本体 Demo，`45cd2f51` | 0.251 m/s | −0.546 m/s |
| 固定 120 mm 前视第 50 次，`fd138e91` | 0.131 m/s | −0.415 m/s |
| 130 mm 姿态放宽支总计 700 次，`a0c31c0e` | 0.146 m/s | — |

前两行从各自发布包的 `speed-change/velocity.csv` 取索引 150 至 199，逐帧用机身坐标系的实测横向速度减去同帧指令。两组各 50 帧全向指令指定的一侧移动。末行取发布包 `eval-climb-relax.json` 中该分段的结果。该档案未包含这个用例的速度轨迹。三份归档的 SHA-256 均与 Release 记录一致。 [纯本体开发集](https://github.com/Mtrya/go2-stride/releases/tag/go2-preset-acceptance-dev) · [固定 120 mm 前视](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-120mm-stairs) · [700 次前视](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-grid-130-starthold)

700 次前视分支末轮配方的随机前进上限是 1.0 m/s，1.8 m/s 的锚点只采样直线。正在准备的 [#410 纯本体对照](https://github.com/Mtrya/go2-stride/issues/410) 也只有 2.0 m/s 直行锚点，随机前进上限为 0.90 m/s。两份配方都缺少这一速度段的联合指令。Margolis 等在 §3.3 按纵向速度和偏航速度的联合分布处理高速转弯的限制。他们单独采样横向速度。本试验用匹配分叉直接判断 Go2 的横向响应，再选择训练变更。 [Rapid Locomotion via Reinforcement Learning](https://journals.sagepub.com/doi/10.1177/02783649231224053)

## 匹配回放

用上表同一份发布权重逐个运行。开发用例的前缀、后续反向和停步、标准平地与评分窗口均取自现有验收。七个分支只更改高速转弯的指令，包括继续直行，原组合与其左右镜像，以及分别将横移、偏航清零的对应分支。脚本逐帧核对分叉前的机身、足端与力矩记录。

```bash
uv sync --locked
uv run --locked python tools/eval_running_turn.py \
  /path/to/checkpoint.pt runs/running-turn/first-replay
MUJOCO_GL=egl uv run --locked python tools/eval_running_turn.py \
  /path/to/checkpoint.pt runs/running-turn/videos --video
```

每个分支保存速度、足端、机身与关节 CSV。汇总记录权重 SHA-256、分叉前帧数、三轴跟踪误差及实测均值。计分窗未跑完的分支以 `null` 记录该窗结果。比较只偏航与直行的横向速度差，可以定位偏航伴随的横向移动。比较组合与只偏航的差，可以量化已有偏航时新增横移指令的效果。只横移与直行的差给出无偏航时的参照。两种转向符号都有记录。

## CPU 分叉回放

使用官方 MuJoCo 4.1.0 WebAssembly 的双精度物理及固定的 Go2 模型。继续使用仓库的 PyTorch 权重加载、观测、动作和评分路径，在 WebAssembly 中运行仿真子步与关节 PD。两份权重各跑七条真实分叉，所有回放都完成 500 个控制步，每份权重的七条分支前 100 帧记录相同。CPU 回放保存原始轨迹和评分，没有渲染录像。 [原始 CSV、评分和适配代码](https://github.com/Mtrya/go2-stride/releases/tag/go2-running-turn-diagnostic) · [MuJoCo 4.1.0 WebAssembly](https://github.com/google-deepmind/mujoco/tree/4.1.0/wasm)

纯本体的原组合与发布的原生 MuJoCo 回放逐帧核对。转弯结束前的机身坐标最大绝对差为 0.083 μm，完整 500 帧的最大差为 0.801 μm，三轴转弯 RMSE 最大差约 0.000000041。700 次前视的归档含同用例的评分，横向 RMSE 分别为 0.146300426 和 0.146300492 m/s，三轴 RMSE 最大绝对差为 0.00000445。

表中是后半段机身横向速度均值的配对差，单位为 m/s。原组合给定横移 −0.30 m/s 和偏航 +0.90 rad/s，镜像组合反转这两个符号。

| 权重与方向 | 只偏航减直行 | 组合减只偏航 | 只横移减直行 |
| --- | ---: | ---: | ---: |
| 纯本体，原方向 | −0.430 | −0.107 | −0.111 |
| 纯本体，镜像 | +0.488 | +0.099 | +0.105 |
| 700 次前视，原方向 | −0.286 | −0.147 | −0.249 |
| 700 次前视，镜像 | +0.251 | +0.152 | +0.227 |

两份权重在横移命令为零时，高速偏航已带来与组合横移同向的侧漂。纯本体只横移时的响应量也低于 0.30 m/s。700 次前视的组合横向 RMSE 在原方向为 0.146 m/s，镜像为 0.125 m/s。训练对照应先覆盖双向高速只偏航和三轴组合，保留直线高速锚点，同时量化零横移偏航时的漂移与组合跟踪。当前证据适用于平地和这两份权重。

## 公开 Demo 的平地满杆响应

用 [#438 的极端验收](https://github.com/Mtrya/go2-stride/issues/438) 暴露的横向反向作诊断。公开前视与纯本体各跑七支。复用 #372 平地极端回放前 130 步，分叉后 30 步为比较窗。转向和横移分别取 ±1.5 rad/s 与 ±0.5 m/s，前进保持 2.0 m/s。每份权重的七支在分叉前完全一致。

| 权重与方向 | 组合实测横速 | 仅转向减直跑 | 组合减仅转向 |
| --- | ---: | ---: | ---: |
| 前视，正 | −0.084 | −0.223 | +0.200 |
| 前视，负 | +0.013 | +0.252 | −0.177 |
| 纯本体，正 | −0.158 | −0.320 | +0.132 |
| 纯本体，负 | +0.252 | +0.348 | −0.126 |

数值为机体系横向速度，单位 m/s。加横移时，两份策略在两个方向都有同向增量。偏航伴随的反向侧漂更大，四个组合的平均横速仍与横移指令反向。纯本体负向组合于 3.38 s 机身触地，晚于 3.20 s 的比较终点。结论限于公开 Demo 和本组入场条件。续训后同时比较零横移转向和组合横速。 [14 支轨迹、复算和复跑命令](https://github.com/Mtrya/go2-stride/releases/tag/go2-434-demo-full-stick-lateral-pairs)

## 公开 Demo 的开发转弯录像

两份公开 Demo 各复跑七支。每组入场 100 步的速度、足端与机身记录相同，十四支均完成 500 步，无摔倒。原组合后半程的横向 RMSE 为前视 0.150 m/s、纯本体 0.251 m/s，均高于 0.130 m/s 的门槛。转弯保持 +0.90 rad/s 偏航时，零横移相对直跑的机身横速度变化分别为 −0.264 与 −0.430 m/s。再叠加 −0.30 m/s 横移指令后，变化进一步增加 −0.170 与 −0.107 m/s。两份公开权重都出现偏航伴随的侧漂，纯本体在这组固定指令下漂移更大。

四段录像对应每份权重的原组合与零横移转弯。画面用 MuJoCo 4.1.0 WASM 回放保存的关节位姿和固定 Go2 网格重建，显示实测横向速度和四足接触状态。画面抽查覆盖 2.24、3.04、3.84 s，原组合和零横移分支在转弯后半程均仍可见交替支撑。两份策略的原组合 50 步计分窗内，对角足对支撑分别为 42%／38% 和 42%／28%。这些是固定平地开发序列的录像与测量。 [录像、14 条轨迹与复跑脚本](https://github.com/Mtrya/go2-stride/releases/tag/go2-434-demo-turn-videos)

## 同预算训练对照

从发布的纯本体 Demo 权重 `45cd2f51…` 延续训练。两组沿用 #410 对照配方中的速度锚点、地形、高度采样及奖励，各做 200 次更新，每组 4,915,200 条原始转移。处理组把平地每次重新抽样时的 15% 分给高速转弯，平分为零横移转弯和带横移转弯，两个方向均有覆盖。前向范围为 1.4–1.8 m/s，偏航绝对值为 0.6–1.2 rad/s。带横移的绝对值为 0.2–0.4 m/s，方向与偏航相反，与本次失分组合及镜像一致。12% 的 2.0 m/s 直行锚点维持原采样概率。两组训练日志都统计五类在平地实际执行的高速指令步数。

```bash
set -e
uv sync --locked --extra genesis
checkpoint=/path/to/go2-proprioceptive-run-rough.pt
for arm in control combined; do
  recipe="configs/running-turn-$arm.toml"
  out="runs/434-$arm"
  uv run --locked python tools/check_init_policy.py "$recipe" "$checkpoint"
  uv run --locked --extra genesis go2-genesis-train --device cuda \
    --config "$recipe" --init-policy "$checkpoint" --output "$out"
  uv run --locked python tools/eval_running_turn.py "$out/policy-0200.pt" "$out-turn"
  uv run --locked python tools/eval_acceptance.py "$out/policy-0200.pt" \
    "$out-dev" --split dev --no-video
done
```

用两种方向的零横移偏航及原组合判断侧漂与跟踪误差是否改善，并核对直线高速、急停、六向、地形及高度指标。保留原生渲染录像，最终权重冻结后再跑预留集。两份配方已用发布权重通过续训兼容性检查。实际训练和原生渲染仍待运行。
