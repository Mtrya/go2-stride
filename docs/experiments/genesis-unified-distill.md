# Genesis 固定示范与学生回标训练

[#247](https://github.com/Mtrya/go2-stride/issues/247) 检查 #243 由多份 Actor 组成的转向和后退教师，能否压缩为一个在 Genesis 采样训练、由 MuJoCo 直接加载的本体 Actor。两组比较固定示范与学生自身状态上的教师标签。Rusu 等以多来源监督合并策略，Ross 等讨论了闭环动作改变后续观测分布。此处两组共用一个关节动作输出，以教师有界动作作监督。 [#243](terrain-yaw-blend.md) · [Rusu 等](https://arxiv.org/pdf/1511.06295) · [Ross 等](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf)

## 配置与复跑

Ubuntu CPU，Genesis 1.5.0、MuJoCo 4.1.0、锁定 PyTorch，控制周期 20 ms，种子 1。两组初始化为同一份地形 Actor 并共享第一轮轨迹。四轮各设 16 个环境，四个平地环境轮换覆盖 16 种指令，其余环境均匀覆盖坡面、台阶和障碍的三个开发级别。平地先停 0.8 s，再执行各自的 6 s 指令。地形先停 0.6 s，再执行 0.50 m/s 前进，结束前归零。每轮最多 430 步，只收集各环境首次终止或穿过课程终点前的样本。开发训练地形种子使用 Genesis 原生成规则，完整参数随记录发布。

固定组由同一个教师执行每轮指令，学生组在第 2–4 轮由上一轮模型执行，并在学生实际观测上查询同一个教师。两组累计数据，每轮 150 次 Adam 更新，学习率 0.00005、批量 256。只更新普通 Actor，以有界关节动作均方误差训练。批量教师输出和 #243 逐状态实现抽查的最大绝对差为 6.11 × 10⁻⁷。

从 #241 收集四份权重及同名校验清单。将权重与发布的 `run.py` 和 `yaw_replay.py` 放在同一输入目录。 [来源](terrain-yaw-handoff.md) · [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47455601714)

```bash
git switch --detach 71a21739c10ba5b318c34826d9c4307a53a48ede
input=/path/to/fixture
scratch=$(mktemp -d)
(cd "$input" && sha256sum -c weights-sha256.txt)
uv run --locked --extra genesis python "$input/run.py" "$input" "$scratch/result"
python /path/to/audit-genesis-unified-distill.py "$scratch/result"
```

复算脚本需与 `audit-terrain-yaw-blend.py` 同目录。将 #243 的解包目录传给 `--previous` 可验证共享轨迹。原始归档 SHA-256 为 `5ff36bfd1e50b43e5b5ddca50e3ff3cc00689d92cb345bbeab9c9dad2a1c1511`。 [普通权重、训练日志、回放与复算](https://github.com/Mtrya/go2-stride/releases/tag/genesis-unified-distill-cpu)

## 结果

小规模训练先验证了普通 checkpoint 的生成和 MuJoCo 加载。正式固定组与学生组各训练 600 次优化，最终累计 16,608 和 18,006 帧，学生组的状态不同也改变了每轮终止后保留的样本数。两组第 4 轮末批动作 MSE 分别为 0.00121 与 0.00175。91 项测试通过、15 项跳过。在相同指令上复算 205 条回放，教师的 36 条共享轨迹与 #243 逐帧一致。

| 普通 Actor 或教师 | 开发地形 | 地形末段停步 | 纯转向与停步 | 纯后退与停步 |
| --- | ---: | ---: | ---: | ---: |
| #243 教师 | 10/10 | 10/10 | 12/12 | 2/3 |
| 固定组第 2 轮 | 8/10 | 1/10 | 4/12 | 0/3 |
| 固定组第 4 轮 | 9/10 | 7/10 | 3/12 | 1/3 |
| 学生组第 2 轮 | 10/10 | 6/10 | 6/12 | 0/3 |
| 学生组第 4 轮 | 9/10 | 10/10 | 5/12 | 0/3 |

学生组第 2 轮在 6.98 s 四足越过 55 mm 障碍。第 4 轮虽然于 5.82 s 清障，却未在路线边界内完成，该轮十个开发场景的末段均达到停步门槛。第 2 轮通过的六段偏航全部为左转。从站姿请求 −0.40 rad/s，它实测 −0.061 rad/s，至少一足零完整摆动，教师 −0.264 rad/s 且四足至少各摆动 25 次。从站姿请求 −0.50 m/s，它实测 −0.023 m/s，至少一足零完整摆动，教师 −0.417 m/s 且每足至少两次。第 4 轮两项分别约 −0.038 rad/s 和 −0.019 m/s。教师及四个学生评估检查点均在负向三轴满量程摔倒，学生组第 2 轮还在正向三轴满量程摔倒。

## 结论

从 Genesis 采样可生成标准检查点，并在 MuJoCo 获得十条开发地形通过，但本预算下两种采样方式都未同时保住纯右转、纯后退、停步和地形。下一步值得直接核对冻结教师在 Genesis 与 MuJoCo 的纯右转和后退运动，区分采样源中的运动缺失与学生闭环退化。此轮仍缺预留地形和手柄遥控，尚未形成可交独立验收的统一策略。 [独立验收 #27](https://github.com/Mtrya/go2-stride/issues/27)
