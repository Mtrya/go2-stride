# 延长台阶训练回合能否改善平台出口落地

[Issue #57](https://github.com/Mtrya/go2-stride/issues/57) 对比 Genesis 在机身到达原结算线即重置，与走过平台远端再结算这两种设置。用同一份已经完成 45 mm 登阶、随后在出口摔倒的权重作起点。训练中先查有没有回合实际到达出口，再看固定 MuJoCo 场景是否能在保留四足登阶的同时完成落地。

## 运行设置

起点为平衡采样的 `training/policy-0150.pt`，SHA-256 为 `905fb30e3d54d19b11977a431b18b70c7faaba803840145823c389e29e477f21`。两组共用平衡采样配置、种子 1、32 个环境、每轮 24 步和 75 次更新，每组共 57,600 条转移。两组的初始学习率及上限均为 0.00005，每 25 次保存一次。课程的唯一配置差异为 `stair_exit_clearance_m` 取 0.00 或 0.45。原结算线为 x = 1.81 m，平台远端为 3.61 m，延长组的结算线为 4.06 m。进入每个区间的回合数按台阶高度分层计数，每回合每条线只计一次。先用固定源权重单独跑 600 步每环境，不进行 PPO 更新，随后两组从新的 Genesis 进程开始训练。 [起始权重及原场景](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-balanced-commands) · [原台阶轨迹](https://github.com/Mtrya/go2-stride/releases/tag/stair-terminal-replay)

以下命令复训。用归档中的两个 TOML 配置；运行记录中的曝光计数由同档案的采样脚本生成。

```bash
source=/path/to/rough-terrain-balanced-commands/training/policy-0150.pt
archive=/path/to/stair-exit-training
scratch=$(mktemp -d)
for arm in standard extended; do
  uv run --locked --extra genesis go2-genesis-train --device cpu --seed 1 \
    --num-envs 32 --rollout-steps 24 --iterations 75 \
    --config "$archive/$arm.toml" --init-policy "$source" --output "$scratch/$arm"
done
```

逐检查点使用相同的 8 s 速度序列，先静止 0.6 s，再向前 0.5 m/s 共 6.4 s，最后停止 1 s。MuJoCo 的 25 mm、45 mm 台阶及 30 mm 障碍按原开发场景参数生成。主要判据为 45 mm 场景机身到达路线终点、四足完整过末级及 8 s 全段无摔倒。出口落地时间取平台远端后、球后缘过线且球心低于 0.04 m 的首个足端接触采样。平地停步取最后 0.5 s 机身 XY 速度范数的中位数。 [评估命令与场景复建](stair-terminal-diagnostics.md)

## 训练曝光与实际结果

训练在 Ubuntu CPU 使用 Genesis 1.5.0 和锁定依赖完成，两组均跑满 75 次更新。下表每组三个数依次对应 12、25、45 mm 台阶。 [实训及回放 CI](https://github.com/Mtrya/go2-stride/actions/runs/47107395582)

| 阶段 | 设置 | 到达原结算线 | 到达平台远端 | 到达延长结算线 |
| --- | --- | --- | --- | --- |
| 初始权重单独回放 | 标准 | 5 / 4 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 初始权重单独回放 | 延长 | 5 / 3 / 0 | 5 / 0 / 0 | 5 / 0 / 0 |
| 短续训 | 标准 | 10 / 7 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 短续训 | 延长 | 11 / 7 / 0 | 11 / 5 / 0 | 9 / 3 / 0 |

源权重在 MuJoCo 45 mm 台阶于 4.86 s 四足越过末级，7.50 s 机身到达平台远端，7.52 s 首次记录平台下方足端接触，7.88 s 摔倒。标准组第 25 次检查点也达到远端，6.30 s 出现下方接触，6.46 s 摔倒。标准组后两个检查点和延长组全部三个检查点均未四足登上 45 mm 台阶。

25 mm 台阶上，延长组第 25 次检查点四足在 4.50 s 清障，7.08 s 开始出现下方接触，跑满 8 s。标准组三个检查点均未清障，延长组后两个检查点清障后摔倒。两组续训权重都未通过源权重能完成的 30 mm 障碍路线。平地末半秒运动速度中位数，源权重为 0.295 m/s，标准组各检查点为 0.358–0.440 m/s，延长组为 0.294–0.302 m/s。该平地序列只核对前行接停步。

延长终点确实增加了低级台阶的下平台曝光，但最高级在这份训练预算中未到达原结算线。这个对照无法判断 45 mm 的落地能力能否经训练改善。在开展更高预算的对照前，可先检查从明确可到达高平台出口的初始状态或训练配方能否采到 45 mm 落地回合。预留地形留给独立验收。归档包含起始权重 SHA-256、两组配置、六份续训权重、日志和固定回放轨迹。 [下平台课程调研](../research/curriculum/terrain-and-command-curricula.md) · [权重、配置与数据](https://github.com/Mtrya/go2-stride/releases/tag/stair-exit-training-cpu)
