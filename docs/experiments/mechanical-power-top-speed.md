# 提高 mechanical_power 对极速、腾空与地形通过的影响（#545）

对应 Issue：[#545](https://github.com/Mtrya/go2-stride/issues/545)（#542 预注册的下一单变量；依据 [#536](https://github.com/Mtrya/go2-stride/issues/536) 审计）

## 问题

#536 测得 `mechanical_power` 在 2.0 m/s 段只有 -0.008/步，能量项几乎不起作用；Fu et al. 2021 用 `0.04·τᵀq̇` 的能量项塑造出 walk/trot/gallop。本实验单独把 `mechanical_power` 从 0.01 提到 0.05，检验 400 次续训能否提高 2.8 m/s 的实测速度或腾空占比，同时保持开发集。

## 做法

- 配方 `configs/perceptive-v2-stage-c-power-high.toml`：相对 #530 关门控配方只改 `mechanical_power = 0.05`、`iterations = 400`；`dof_acc` 保持 0.05。
- 起点 #530 `policy-0200.pt`，1024 环境、seed 1、Colab T4；开发集 `--split dev --no-video`；本地 `tools/probe_top_speed.py`。
- 2.8 m/s 段另录 MuJoCo 视频（`power-2.8.mp4`，4 s，50 Hz），并抽 25 帧/1 s 与 8 帧/4 s 两张拼图，由独立视觉 agent 只按可观察现象评步态。

## 结果

### 极速与腾空

| 命令 | #530 基线 | #542 dof_acc 0.01 | #545 power 0.05 |
| ---: | ---: | ---: | ---: |
| 2.5 m/s vx / 腾空步 | 2.226 / 5.3% | 2.250 / 3.9% | 2.282 / 0% |
| 2.8 m/s vx / 腾空步 | 2.305 / 7.9% | 2.355 / 6.6% | **2.388 / 19.7%** |

预注册判据“2.8 m/s vx 提高 ≥0.2 m/s 或 2.0 m/s 以上腾空提高 ≥3 个百分点”：vx 只提高 0.083 m/s，但腾空步占比提高 11.8 个百分点，**数值上满足腾空分支**。但视频复核给出了关键限制：

- `2.8-feet.csv` 显示 15/76 个晚段控制步四足同时离地，时间戳为 2.56、2.66、…、3.96 s——每 0.1 s 出现一次，每次只有 1 个控制步（0.02 s）。
- 独立视觉 agent 对 25 帧/1 s 的拼图判读：步态是约 3 Hz 的**对角小跑**，相邻帧中没有一帧四足同时离地；摆动足离地清晰、无拖脚，机身保持低伏、轻微前倾，无侧倾/失稳。
- 因此 +11.8 个百分点的“腾空”是**瞬时单步离地**的计数增加，不是持续的飞行相。若按“连续离地 ≥3 个控制步（60 ms）”定义腾空，本臂与基线都没有持续飞行。这个指标差异应在后续高速验收中修正，避免把单步离地读成跑步。

### 开发集

**12/17**（#530 与 #542 分别 12/17、13/17）。失败 `height`、`low-friction`、`obstacles`、`rubble`、`stairs`，`extreme` 不计入。

- `low-friction` 收窄为只剩 `left-oblique/vy_rmse`（#530 是 `terrain-stop` 四足着地/抬脚）；
- `rubble` 反而丢掉路线（`route=False`，另有 `finish/vx_rmse`、`stand` 四足着地/抬脚）——能量项在此反而损害了末段稳定；
- `stairs` 仍只差 `terrain-stop`；训练最高档 1771 crossing / 68 failure（0.038），reward 2.547、falls 1。

## 结论

1. **速度假设仍不成立**：`mechanical_power` 0.05 没有把极速推过 2.4 m/s，也没有产生持续的飞行相；它改变的是接触时序，让单步离地更频繁。
2. **“腾空占比”指标需要区分瞬时离地与持续飞行**：本臂数值上满足预注册的 +3pp，但视频证明不是跑步/腾空步态。建议探针增加“最长连续离地步数/占比”或“飞行相时长分布”，高速验收同时给出视频。
3. 开发集 12/17，低于 #542 的 13/17；`rubble` 路线退化抵消了 `low-friction` 的收窄。单变量能量项在 400 次内不是提升整体通过的正确杠杆。
4. 下一步按审计 Top 2 转向**自适应速度课程**（固定平地先把命令分布从低速扩展到 2.8），而不是继续在奖励权重上做单变量；若需要组合臂，可再测 `dof_acc=0.01 + mechanical_power=0.05`，但当前证据不支持它优先于课程。

## 产物

- 极速 summary：`assets/top-speed/545-power-high.json`；
- 权重、训练日志、开发集输出、视频与抽帧拼图：[go2-545-power-high](https://github.com/Mtrya/go2-stride/releases/tag/go2-545-power-high)。
