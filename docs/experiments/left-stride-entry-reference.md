# 从主候选停稳姿态重放左移参考

[#306](https://github.com/Mtrya/go2-stride/issues/306) 复核 [#303](flat-swing-reference-training.md) 的左移接管结果。让 #299 仅接令第 100 次或 #303 参考第 100 次完成自己的 1 s 停步，再用 #152 已发布权重执行 +0.25 m/s 左移。在总共 6 s 左移指令中，测试参考维持全段，以及在 0.5／1／1.5／2／2.5 s 交还给原权重。原权重全程运行作为对照。每组的交还点之前，动作、观测与机身轨迹与全段参考逐帧相同。接管后的换脚只统计候选实际执行的剩余时间。14 条回放均完成 400 步且无摔倒，原始轨迹独立复算判定一致。

从 #299 权重的停稳状态起步，#152 参考全段四足摆动 18／2／40／45 次，左前足第一次完整摆动在运动开始后 0.10 s。横移和偏航中位数分别为 +0.320 m/s、+0.151 rad/s，首尾停步及运动均通过固定判据，左前足支撑滑速中位数 0.182 m/s。这个起点与主候选一致，已保留逐帧观测和有界动作。五个提前交还时刻均未让原权重的左前足完成摆动。

从 #303 参考末权重的停稳状态起步，全段参考只让右前足完成一次摆动，最后停步也未通过。交还 2 s 的分支中，左前足在接管后 1.46 s 完成唯一一次摆动。相比 #303 中使用参考自己的停步姿态时，候选在相同 2 s 交还时间曾完成两次。这说明站停形成的物理状态会改变之后的换脚。主候选兼容的整段轨迹可用于下一次检验接令参考，仍需在普通单一 Actor 的自主回放中验证。 [参考数据、逐帧轨迹和复跑脚本](https://github.com/Mtrya/go2-stride/releases/tag/left-stride-entry-reference-mujoco)

从 [#299](https://github.com/Mtrya/go2-stride/releases/tag/left-turn-reference-windows-t4) 取 `policy-entry-0100.pt)，从 [#303](https://github.com/Mtrya/go2-stride/releases/tag/flat-swing-reference-training-t4) 对照归档取 `reference/policy-0100.pt)，从 [#152](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-stop-tracking-cpu) 取 `policy-0030.pt`。在本次 [执行版本](https://github.com/Mtrya/go2-stride/commit/7f0daac1c65838acda7ed291c023590b980b3832) 运行归档脚本。

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl
PYTHONPATH="$PWD/tools" uv run --locked python /path/to/replay-left-entry.py \
  /path/to/policy-entry-0100.pt /path/to/reference/policy-0100.pt \
  /path/to/policy-0030.pt /path/to/new-output
```
