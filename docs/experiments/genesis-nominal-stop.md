# Genesis 名义停步标签的单一策略对照

[#257](https://github.com/Mtrya/go2-stride/issues/257) 比较只改变平地运动后归零的示范动作，能否让同一份本体 Actor 学会站稳并保住短停后的右转。#255 的 0.24 s 名义关节角插值能使所有开发回放中的六秒段停稳，但采用外部插值的学生仍有两个短停后右转的右后足摆动不足。Ross 等指出动作会改变后续观测，因此两个训练组都使用原动作与名义插值在 Genesis 产生的状态。 [#255](nominal-stop-target.md) · [Ross 等](https://proceedings.mlr.press/v15/ross11a.html)

## 配置与复跑

Ubuntu CPU、锁定的 Genesis 与 MuJoCo、20 ms 控制周期、随机种子 1。两组从 #253 的 `stop-stratified-2.pt` 初始化，只更新无记忆本体 Actor。沿用 #253 的 16 个多地形环境、Adam 学习率 0.00005、每批 256 帧，四轮各 150 次更新，32 帧纯后退、32 帧纯右转、32 帧运动后平地归零。同一循环把完全相同的批索引送给两个模型。两组保留共同地形和运动帧，替换原来平地归零帧，增加 16 条开发指令在两种冻结动作下访问的平地轨迹。第一轮包括两条六秒后再前进，第三轮包括一秒后 −0.40 rad/s 再右转的两个失败前缀。两组仅平地有非零前序的全零指令标签不同，插值从上个动作开始，12 步后归零。 [#253](genesis-stratified-stop.md)

正式回放直接加载普通 Actor，覆盖 #255 的 27 条平地开发指令，以及十个开发地形的原版和六秒末段。核对原速度与足端摆动门槛、停步首秒与末两秒判据、再前进、清障和摔倒。Genesis 的配对轨迹使用足端链接净竖向力超过 1 N 判为触地，MuJoCo 使用足端球与环境接触，分别报告两端观测。预留地形用于最终验收。

从 #241 获取四份冻结策略权重，从 #253 获取第 2 轮普通 Actor，和归档中的 `run.py`、`stratified.py`、`unified_replay.py`、`yaw_replay.py`、`stop_replay.py` 及校验清单放在同一目录。 [#241](terrain-yaw-handoff.md) · [#253 发布](https://github.com/Mtrya/go2-stride/releases/tag/genesis-stratified-stop-cpu)

```bash
git switch --detach 02cfdd7ac4feb848fef743bbfc962ce73dcbcaa5
input=/path/to/fixture
scratch=$(mktemp -d)
(cd "$input" && sha256sum -c weights-sha256.txt)
uv run --locked --extra genesis python "$input/run.py" "$input" "$scratch/result"
python /path/to/audit-stop-target.py "$scratch/result" > "$scratch/mujoco-audit.jsonl"
python /path/to/audit-genesis-nominal-stop.py "$scratch/result" > "$scratch/genesis-audit.jsonl"
python /path/to/summarize-stop-target.py "$scratch/result" "$scratch/mujoco-audit.jsonl" --training
python /path/to/audit-go2-gait-phase.py "$scratch/result"
```

## 结果

实际作业 104 项测试通过、2 项跳过，另有 3210 条警告。核对八份普通 Actor、32 条 Genesis 配对回放与 235 条正式 MuJoCo 回放。每轮两个 Actor 用同一批索引，第 4 轮每组 38,400 帧中有 11,065 帧平地运动后归零。所有 Genesis 配对的首次归零前机身速度、位置、接触和动作一致。两组各有 20 个归零段，原动作首秒通过 20/20，16 个六秒段均未站稳。插值首秒通过 18/20，16 个六秒段全部站稳。长停后重新前进均通过，两个短停后 −0.40 rad/s 右转在教师两组均为右后足 25 次完整摆动。 [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47469114996)

| MuJoCo 权重 | 平地六秒组首秒 | 平地六秒停稳 | 右转运动 | 右转后首秒 | 右转后六秒停稳 | 地形首秒 | 地形六秒停稳 | 原地形通过 | 长停后再前进 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 起点 | 1/27 | 0/27 | 6/6 | 0/6 | 0/6 | 0/10 | 0/10 | 9/10 | 2/2 |
| 原标签第 2 轮 | 5/27 | 0/27 | 4/6 | 1/6 | 0/6 | 0/10 | 0/10 | 8/10 | 2/2 |
| 名义第 2 轮 | 23/27 | 9/27 | 0/6 | 6/6 | 6/6 | 9/10 | 1/10 | 8/10 | 2/2 |
| 原标签第 4 轮 | 10/27 | 0/27 | 3/6 | 0/6 | 0/6 | 4/10 | 0/10 | 8/10 | 2/2 |
| 名义第 4 轮 | 22/27 | 9/27 | 0/6 | 6/6 | 6/6 | 10/10 | 2/10 | 9/10 | 2/2 |

站姿 −0.40 rad/s 的实测偏航从起点 −0.272 降到名义第 4 轮 −0.009 rad/s，右后足由 2 次完整摆动降到 0。前进、后退后经 1 s 停歇再给相同右转，名义第 4 轮只测得 −0.006、−0.010 rad/s，右后足各为 0、2 次。原标签第 4 轮在这两段仍测得 −0.267、−0.263 rad/s，但右后足各为 0 次。名义标签导致的偏航衰减，以及续训两组都出现的某些足端退步，在本轮都有直接证据。名义第 4 轮继续通过 30 mm 障碍，全足越过末障的时间从 5.96 s 变为 6.34 s。55 mm 障碍的原版和延长路线均未通过，延长路线的末段达到六秒停稳判据。

名义第 4 轮平地 0.50 m/s 前进中的双对角支撑占比为 0.12，完全两足接触的对角组切换 7 次，机身上下位移峰峰值 0.044 m。起点的对应统计为 0.13、2 次和 0.044 m。这里只做轨迹诊断，本轮未录制普通 Actor 的步态视频。第 4 轮目标拟合 RMSE 在名义组首秒为 0.146 rad，后一秒以后为 0.098 rad。原标签组为 0.033 和 0.014 rad。名义组右转目标误差 0.050 rad，原组为 0.014 rad。

## 结论

名义站姿的标签在普通 Actor 上确实能改善部分持续静止。直接用相同目标回归权重时，右转偏航和摆足出现严重退步，两个检查点都无法完成一条右转加停步路线。下一轮应直接约束非零指令下的动作变化并核对真实闭环轨迹，判断停步能否和右转共存，再考虑完整验收。预留地形和实时手柄继续等待统一候选。

归档 SHA-256 为 `eb8f78df7a629c2caa598d1d680e36d409385690f5ea01dbf290dc357444b4e5`。 [权重、轨迹与复算](https://github.com/Mtrya/go2-stride/releases/tag/genesis-nominal-stop-cpu)
