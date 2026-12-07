# 等高 130 mm 障碍的侧界保持

[#432](https://github.com/Mtrya/go2-stride/issues/432) 检验只在最高档、向前直行的障碍回合加入侧偏代价，能否减少出界并保住四足清障。

两组从 [700 次姿态放宽支](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-grid-130-starthold) 的 `grid-130-climb-relax/policy-0200.pt` 继续训练。起点 SHA-256 为 `a0c31c0e3c5acac7577cdb867a04532e65cb044814c4038a95756aae37cca81a`。两组各用 1,024 环境、24 步、200 次更新和种子 1。处理组只在 130 mm 顶档启用权重 0.5。当前 115 mm 次高档沿用原奖励。

```bash
set -e
uv sync --locked --extra genesis
checkpoint=/path/to/grid-130-climb-relax/policy-0200.pt
for arm in control top; do
  recipe="configs/obstacle-top-lane-$arm.toml"
  out="runs/432-$arm"
  uv run --locked python tools/check_init_policy.py "$recipe" "$checkpoint"
  uv run --locked --extra genesis go2-genesis-train --device cuda \
    --config "$recipe" --init-policy "$checkpoint" --output "$out"
  uv run --locked python tools/eval_acceptance.py "$out/policy-0200.pt" \
    "$out-dev" --split dev --no-video
  MUJOCO_GL=egl uv run --locked python tools/eval_obstacle_start_wait.py \
    "$out/policy-0200.pt" "$out-uniform-130" --video
done
uv run --locked python tools/summarize_obstacle_lane_training.py \
  runs/432-control/training.jsonl runs/432-top/training.jsonl
```

按相同更新数比较各速度已结束的回合。每条训练日志已经把事件累计至当前更新，分母为最高档通过数加失败数，出界事件属于失败的一部分。零回合的比例记为 `null`。旧 700 次支最后一次更新的实测计数如下。

| 速度 | 已结束回合 | 通过 | 出界 |
| --- | ---: | ---: | ---: |
| 0.34 m/s | 61 | 2 | 32 |
| 0.50 m/s | 73 | 15 | 27 |
| 0.75 m/s | 105 | 11 | 48 |

MuJoCo 用相同开发场景比较两档速度和四组起步等待，0.60 s 是固定路线条件。每组保留首次出界、首次到达、四足全清及摔倒结果。成功要求界内到达、出界前四足全清且无摔倒。除等高路线外，逐项复查旧权重已经通过的 11 个官方开发用例。真实等预算续训结果等待归档。
