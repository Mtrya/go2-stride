# 零指令启动偏航的双模拟器回放

[#195](https://github.com/Mtrya/go2-stride/issues/195) 用已发布的四份三轴权重，检查 #193 小步长组末期的零指令启动偏航在 Genesis 中是否也出现。#193 在 MuJoCo 复用了同一个重置场景，起点启动偏航残速中位数为 0.076 rad/s，小步长第 60 次为 0.192 rad/s。Dao 与 Fern 在 Go2 中比较本体状态和关节目标来定位动力学差异。本轮有共同的重置条件，因此进一步用同一段关节目标分别驱动两个模拟器。 [#193 记录](scaled-flat-quarter-actor.md) · [Dao 与 Fern，III 与 IV-B](https://arxiv.org/html/2604.11090#S3)

## 方法与复跑

在锁定的 Genesis 1.5.0 和 MuJoCo 4.1.0、Ubuntu CPU 上运行。两端共用权重携带的关节顺序、姿态、增益和 20 ms 控制周期。Genesis 固定种子 1、足端摩擦倍率 1.0。每份权重跑四个 8 s 场景，分别为全程零指令、前进停步、左移停步和固定名义关节角。运动回放先发 1 s 零指令，再发 6 s 的前向 0.50 m/s 或横向 0.25 m/s，最后发 1 s 零指令。分别统计 0.5–1.0 s 和 7.5–8.0 s 的偏航速率，按原平地门槛比较绝对值中位数是否超过 0.10 rad/s。

对起点和小步长末期，另用两个模拟器各自零指令回放的前 50 步关节目标，让另一端执行同一序列。逐帧核对实际送入的关节角，比较两端偏航。位置目标的差异用十二个关节的 RMS 表示。 [双端原回放](scaled-flat-simulator-replay.md) · [运行日志](https://github.com/Mtrya/go2-stride/actions/runs/47406947941)

从 #189 归档取 `stance/policy-0020.pt` 作为 `source.pt`，从 #193 归档取 `quarter-actor/policy-0020.pt`、`quarter-actor/policy-0060.pt` 和 `control/policy-0060.pt`，分别命名为 `quarter-0020.pt`、`quarter-0060.pt`、`control-0060.pt`。将权重、`weights-sha256.txt` 和两个回放脚本放在同一目录，核对摘要后从标签版本的仓库根目录运行。 [起点归档](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-stance-duration-cpu) · [续训权重](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-quarter-actor-cpu) · [本轮轨迹和脚本](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-zero-start-cpu)

```bash
git switch --detach scaled-flat-zero-start-cpu
fixture=/path/to/zero-start-fixture
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c weights-sha256.txt)
uv run --locked --extra genesis python "$fixture/run.py" "$fixture" "$scratch/result"
python /path/to/audit-zero-start.py "$scratch/result"
```

## 结果

32 条闭环回放均达到 400 步，4 条固定目标回放均达到 50 步，没有摔倒。每份权重的双端初始 Actor 输入和首步零指令关节目标逐项相同，最大差为零。下表给出带方向的偏航速率中位数（rad/s）。名义关节角对照四轮均接近零。

| 权重 | 模拟器 | 启动零指令 | 全程零指令末段 | 前进后停步 | 左移后停步 |
| --- | --- | ---: | ---: | ---: | ---: |
| 起点 | Genesis | +0.008 | +0.220 | +0.006 | +0.272 |
| 起点 | MuJoCo | −0.076 | −0.167 | −0.053 | +0.305 |
| 小步长 20 | Genesis | −0.057 | −0.255 | +0.008 | +0.281 |
| 小步长 20 | MuJoCo | −0.079 | −0.167 | +0.009 | +0.310 |
| 小步长 60 | Genesis | −0.161 | −0.194 | −0.283 | +0.270 |
| 小步长 60 | MuJoCo | −0.192 | −0.072 | +0.025 | +0.265 |
| 普通步长 60 | Genesis | −0.282 | −0.193 | −0.447 | +0.159 |
| 普通步长 60 | MuJoCo | −0.393 | −0.037 | −0.312 | +0.250 |

固定目标交叉回放中，发送端和接收端的目标角逐项最大差为零。小步长第 60 次的 Genesis 目标在原端和 MuJoCo 分别得到 −0.161、−0.165 rad/s。MuJoCo 目标在原端和 Genesis 分别得到 −0.192、−0.206 rad/s。目标相同的两端实测关节位置仍有 12–14 mrad 的 RMS 差异，取启动窗口内的帧中位数。

相对名义姿态，起点和小步长第 60 次的首步目标偏移分别为 137.1 和 137.5 mrad RMS。偏移量近似。起点的 Genesis 目标在两端偏航约 +0.01 rad/s，起点的 MuJoCo 目标在两端约为 −0.08 rad/s。该对照把后续目标序列和闭环状态的影响与首步偏移量区分开来。

## 结论

两份末期权重在训练端和部署端均复现启动偏航超限。固定目标后，两个模拟器仍随末期目标序列向同一方向偏航。单独调整 MuJoCo 参数的优先级下降。任务后停步仍存在跨端差异，例如小步长末权重前进后在 MuJoCo 低于门槛，在 Genesis 超限。后续实验需同时考察启动和运动后停步，并保留双端回放。 [主工单 #126](https://github.com/Mtrya/go2-stride/issues/126)
