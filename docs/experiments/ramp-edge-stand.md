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
