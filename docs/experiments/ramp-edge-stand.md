# 坡顶临边停步训练对照

[#436](https://github.com/Mtrya/go2-stride/issues/436) 检查前视零指令训练能否改善坡顶临边停步，保留普通坡面穿越和再起步能力。此前 [#435 的原生回放](https://github.com/Mtrya/go2-stride/issues/435#issuecomment-7497335004) 显示，一个前视权重在延长平台停步时，带落边的真实扫描与冻结历史扫描均触发持续抬脚。对照和训练仅使用开发场景。

## 相同起点与预算

在此分支使用 #409 产出的同一份 160 点 CNN 检查点。两支各续训 300 次更新、128 个环境、每次展开 24 步，每支 921,600 条转移。每个配对使用相同种子；有算力时重复种子 1 和 2。第一个候选设置坡面回合比例为 0.5，控制组沿用配置默认的 0。被选中的坡面回合延长至平台末边。机器狗进入坡顶且名义前视探针查询到真实落边时，给出 1.2 s 三轴零指令，再继续原路线。选中的回合使用临边序列，普通坡面停步和转向只在其余回合中执行及记账。两支其余配置相同。

```sh
uv sync --locked --extra genesis
base=configs/rough-terrain-perceptive-development.toml
run=/path/to/new-ramp-edge-results
weight=/path/to/409-policy-1500.pt
mkdir -p "$run"
uv run --locked python -c '
import sys, tomllib
from pathlib import Path
base, target = map(Path, sys.argv[1:])
text = base.read_text()
key = "[terrain]\n"
assert text.count(key) == 1
changed = text.replace(key, key + "ramp_edge_stand_fraction = 0.5\n")
recipe = tomllib.loads(changed)
assert recipe["terrain"].pop("ramp_edge_stand_fraction") == 0.5
assert recipe == tomllib.loads(text)
target.write_text(changed)
' "$base" "$run/edge.toml"
uv run --locked python tools/check_init_policy.py "$base" "$weight"
uv run --locked python tools/check_init_policy.py "$run/edge.toml" "$weight"
uv run --locked --extra genesis go2-genesis-train --device cuda \
  --config "$run/edge.toml" --init-policy "$weight" --iterations 2 --output "$run/smoke"
for seed in 1 2; do
  for arm in control edge; do
    config="$base"
    if [ "$arm" = edge ]; then config="$run/edge.toml"; fi
    out="$run/$arm-$seed"
    uv run --locked --extra genesis go2-genesis-train --device cuda \
      --config "$config" --init-policy "$weight" --seed "$seed" --iterations 300 --output "$out"
    MUJOCO_GL=egl uv run --locked python tools/eval_acceptance.py \
      "$out/policy-0300.pt" "$out/dev" --split dev --case ramp --case ramp-platform
    MUJOCO_GL=egl uv run --locked python tools/eval_ramp_edge_stand.py \
      "$out/policy-0300.pt" "$out/edge-eval"
  done
done
```

另用相同开发场景评估起点权重。`eval_ramp_edge_stand.py` 沿用两种开发坡面的原入场指令，将最后一次停步扩展到 6 s，再给 3 s 的 0.35 m/s 前进指令。读取末 3 s 的站立指标、停步结束位置与边缘的距离，以及再起步的位移、速度跟踪和摔倒。原开发验收命令保留原有时序和门槛。

检查候选训练日志中的 `terrain.ramp_edge_stand`，其中记录累计的临边零指令控制步与回合数。该计数使用输入给 actor 的探针位置和相应的真实地形高程，在添加扫描高度噪声前判断是否看到实际落边。短跑检查入口、保存和计数字段；覆盖通常要等训练权重能走到坡顶后才出现。正式对照同时保存停步窗的四足着地、速度、再起步、普通坡面通过和是否摔倒。没有真实的覆盖计数与配对结果时，保持 #409 的正式起跑方案。

## 开发回放参照

用 [1200 次历史权重](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-extend-1200) 的 `control-extend/policy-0300.pt` 验证了补充回放入口。以下两支使用 MuJoCo 4.1.0 WASM CPU，完整执行停步和再起步，均未摔倒。该历史权重仅用于验证诊断能区分场景，配对的起点由 #409 提供。

| 场景 | 最后 3 s 四足着地 | 停步水平速度 RMS | 再起步前向位移 | 再起步速度 RMSE |
| --- | ---: | ---: | ---: | ---: |
| 原坡面 | 100% | 0.0011 m/s | 1.118 m | 0.066 m/s |
| 延长坡顶 | 0% | 0.0547 m/s | 1.093 m | 0.161 m/s |

### 公开 Demo 的停步和再起步

使用[公开 Demo 权重](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-terrain-commands) 中的 `perception-terrain-command-results.tar.gz`，取 `perception-terrain-command-control/policy-0100.pt`，SHA-256 为 `852a387c94ce5d8094fe238e6a59f0a5874caebc894269b337437d8163987e94`。在 MuJoCo 4.1.0 WASM CPU 上沿用相同开发路线。延长坡顶加做一条对照，压平扫描只作用于 6 s 停步，将全部探针更新为机器人基座下的地面高度读数；再起步首步恢复完整扫描。对照的停步前 595 步速度和足端接触记录逐行相同。

| 场景 | 最后 3 s 四足着地 | 停步水平速度 RMS | 停步结束至边缘 | 再起步前向位移 | 再起步速度 RMSE | 再起步阶段 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 原坡面，真实扫描 | 150/150 | 0.0006 m/s | 已过边缘 0.839 m | 1.085 m | 0.076 m/s | 完成 3.0 s |
| 延长坡顶，真实扫描 | 37/150 | 0.1188 m/s | 距边缘 0.250 m | 0.351 m | — | 2.10 s 后摔倒 |
| 延长坡顶，仅停步压平扫描 | 150/150 | 0.0008 m/s | 距边缘 0.624 m | 0.770 m | 0.221 m/s | 完成 3.0 s |

原坡面完成停步和再起步，整条路线仍因前置 `finish/vx_rmse` 未通过。延长坡顶的两条轨迹在恢复前进时已经相距 0.373 m。该对照说明停步期间的扫描形状会改变再起步的初始状态，随后路线能否走完也随之改变。它未区分重新看到落边时的距离、姿态和既有动作状态各自的影响。正式配对仍需验收真实扫描下的停步与再起步。[原始轨迹与复算脚本](https://github.com/Mtrya/go2-stride/releases/tag/go2-ramp-edge-demo-restart)

### 首轮正式 CNN 检查点筛选

用同一入口复跑 #409 的第 400、600、1000、1500 次检查点。第 400 次未走到坡面。第 600 次在原坡面和延长坡顶均保持四足接触，停步结束分别距边缘 0.826 和 0.902 m，再起步三秒的位移均低于 0.3 mm。第 1000 次两条路线的末段四足同时着地均为 0%，再起步位移均低于 2 mm。第 1500 次两条路线的末段停步都未执行，策略越过坡顶边缘后分别于 6.60 和 8.98 s 摔倒。

在这四份权重中，第 600 次更适合先检查训练能否获得真实临边零指令样本。是否启动完整配对取决于短跑的覆盖证据，重新起步仍是一项独立的回归判据。[八条原始轨迹与复跑命令](https://github.com/Mtrya/go2-stride/releases/tag/go2-436-joint-v1-ramp-edge)
