# 碎块卡滞时的关节动作与足端接触

发布 0400 在 1.00 m/s 巡航的四次卡滞中，有两次仍在改变关节目标，四次末段都没有扭矩限幅。改变刚度或阻尼会翻转部分结果。复查接触解时发现，25 条轨迹中的 20 条卡滞都伴随同一只脚受到两股近乎反向的巨大水平法向力，5 条通过轨迹中均未见该现象。这个差别会影响如何解读跨引擎失败。 [实验 #632](https://github.com/Mtrya/go2-stride/issues/632) · [巡航起步对照](third-gear-cruise.md) · [训练与部署 #617](https://github.com/Mtrya/go2-stride/issues/617)

## 问题与判据

持续收到前进指令时，目标动作是否已经停下，还是关节仍在跟踪变化的目标？在机身进入碎块后，找出 x 首次进入最终位置 ±30 mm、之后至少 1 s 都没有离开的时刻。将此前 0.50 s 与末 1 s 比较。目标与实测角分别按关节减去窗口均值，再对时间和 12 个关节取均方根。限幅比例按每个 2 ms 物理步中到达控制上限或下限的关节数统计。若四次中至少三次末段两项变化均低于 0.02 rad 且限幅比例低于 1%，优先查如何让策略重新迈步。

参考 [Walk These Ways 的控制实现](https://github.com/Improbable-AI/walk-these-ways/blob/master/go1_gym/envs/base/legged_robot.py#L850-L859)，分别调整比例增益 Kp 或微分增益 Kd。某一方向恢复至少两条 1.00 m/s 路线或使 0.90 m/s 正对照失败，就把相应因素列为训练随机化候选。

## 运行配置

Linux CPU，MuJoCo 4.1.0，PyTorch 2.15.0+cu132。使用 [发布归档](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-570-local-rerun.tar.gz) 中的前视权重 `policy-0400.pt`，SHA-256 为 `c53474fdd13bc56afd36e20f6b30fe5ecad297211f38c44cbb17c449890634e2`。使用 `rough-development` 碎块 4919，120 mm 高度参数，50 mm 格距。重置后等待表中时长，再持续直行 8 s。控制周期 20 ms，每周期 10 个物理步。须在离开 ±1 m 侧界前到达 x=3.20 m，且全程数值有限、无摔倒。未使用预留集。

在 `2f6ca16b5a8fed784fabff682959d7780fea3929` 上记录命令、机身、足端与关节。原增益下五条路线的速度、机身和足端共 15 个 CSV 与[三挡起步轨迹](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-third-gear-entry.tar.gz)和[巡航基准](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-hardening-cruise-baseline.tar.gz)逐字节相同。补录接触方向时使用 `beebb83a545872cb1f46c5a5ede0ab0ad3e7b109`，两版间只改动了台阶演示、测试和说明。25 条复跑逐控制步核对了机身位置、关节角和最后一个子步的控制力矩，11,550 组均完全一致。

将[轨迹、接触解、汇总与脚本](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-rubble-drive.tar.gz)解压到 `evidence`，发布归档解压到 `published`。证据包 SHA-256 为 `db0ba05932fe5a9fd485f25e5837f8e1e29cf57d972a4ed0de5c19f635077c43`。在后一提交的仓库根目录运行，输出目录须为新目录。

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=src:.
fixture=evidence/rubble-drive
weights=published/go2-570-local-rerun/570-rerun/full/policy-0400.pt
uv run --locked python "$fixture/rubble_drive.py" "$weights" replay
uv run --locked python "$fixture/inspect_drive.py" "$weights" replay
uv run --locked python "$fixture/contact_pairs.py" replay
diff "$fixture/pairs.csv" replay/pairs.csv
```

## 结果

25 条路线都完成了全长仿真，无摔倒。表中时间从重置算起，角度单位为 rad。末段跟踪误差是每个控制步结束后的关节角与本步目标之差的均方根。

| 原增益下 1.00 m/s 的等待 | 进入停滞 | 目标变化，前 → 末 | 实测变化，前 → 末 | 末段跟踪误差 | 末段限幅 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 s | 1.54 s | 0.2875 → 0.1240 | 0.1340 → 0.0364 | 0.252 | 0% |
| 0.60 s | 2.96 s | 0.3207 → 0.0552 | 0.1332 → 0.0084 | 0.239 | 0% |
| 2.00 s | 3.48 s | 0.3275 → 0.00047 | 0.1523 → 0.00054 | 0.346 | 0% |
| 3.00 s | 4.48 s | 0.3278 → 0.00040 | 0.1528 → 0.00048 | 0.345 | 0% |

只有后两条满足动作停顿判据。等待 0.60 s 的末 50 帧右前足一直离地，左后小腿也持续接触地形。改变增益后另有一种极端情况，Kp=44、等待 0.60 s 的三挡路线末段有三个关节一直限幅。

| Kp（N·m/rad） | Kd（N·m·s/rad） | 1.00 m/s 通过数 | 通过时的等待 | 0.90 m/s，等待 0.60 s |
| ---: | ---: | ---: | --- | --- |
| 40 | 1.0 | 0/4 | 无 | 通过 |
| 36 | 1.0 | 1/4 | 0.60 s | 通过 |
| 44 | 1.0 | 2/4 | 2.00、3.00 s | 卡滞 |
| 40 | 0.9 | 0/4 | 无 | 卡滞 |
| 40 | 1.1 | 0/4 | 无 | 卡滞 |

### 补查接触方向

原增益等待 0.60 s 时，左后足末段平均垂直净空为 −49 mm。为分辨几何净空和真实接触解，逐控制步取最后一次 `mj_step` 的求解结果，读取后才按积分后的姿态重新检测躯干接触。接触时间比同一行机身状态早 2 ms。依据 [MuJoCo 接触坐标系](https://mujoco.readthedocs.io/en/stable/computation/index.html#contact)与 [mj_contactForce](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-contactforce)，将法向和力换到世界系，统一朝向机器人。

以下为看到异常后追加的描述性检查。同一只脚与高度场在同一采样时刻有两个接触，各自法向力至少 10 kN，两个单位法向的竖直分量绝对值均不超过 0.1，且点积不大于 −0.99。20 条卡滞的末 50 个采样点全部出现这种组合，5 条通过轨迹全程均未出现，后者最大的单点法向力为 3.16 kN。原增益四次等待下，首次记录到该组合分别在 1.558、2.998、3.498、4.498 s，依次位于左后、左后、右前和右前足。

例如 `base/1.00-2.00/contacts.csv` 的 9.998 s，右前足球心 x=1.500006 m，两个接触的有符号距离分别约 −22.006 和 −21.994 mm，接近足球半径的负值。两股接触力的 x 分量为 −325,556 和 +325,386 N，几乎相消。不能将两者的绝对值之和解释为机身所受合力。

## 取舍

两种增益都达到随机化候选判据。下一轮在训练端覆盖这些变化，部署仍用 40 和 1。仅凭这组回放还无法判断随机化训练能否改善通过率。

[MuJoCo 高度场文档](https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-hfield)说明碰撞检测将高度场分解为三棱柱。[维护者对球体陷入高度场的解释](https://github.com/google-deepmind/mujoco/issues/2883)提示软接触允许球体深入相邻棱柱之间。本轮观测与这种现象相符。异常接触和停滞几乎同时出现，时间顺序不足以断定因果。后续比较权重时保留原模型、几何和正式评分，并检查失分路线是否再现这种接触，以免把所有跨引擎卡滞归因于策略不愿迈步。
