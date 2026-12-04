# 当前最佳平地候选的自然步态独立复核

[#156](https://github.com/Mtrya/go2-stride/issues/156) 回答一个 `GOAL.md` 明确要求、但现有实验记录没有回答的问题：**当前通过 4/6 条开发平地路线的候选权重，录像里的步态是否达到「自然的步态」？** 结论是：六条路线的定量结果在独立 Windows 环境逐条复现，但录像与逐足轨迹显示这份权重仍有明显拖脚、左右不对称和零指令碎步，4/6 不能当作步态达标。相关主单 [#126](https://github.com/Mtrya/go2-stride/issues/126)、验收单 [#27](https://github.com/Mtrya/go2-stride/issues/27)，权重来源 [#148](https://github.com/Mtrya/go2-stride/issues/148)。

## 问题与判据

`GOAL.md` 要求平地中速以节奏清楚的对角小跑为参考，演示重点观察拖脚、滑移、机身抖动、连续碎步和落脚稳定性。[#148](https://github.com/Mtrya/go2-stride/issues/148) 的滑移组第 30 次权重是当时最佳候选（4/6 路线、14/14 停步），但它的 Release 只含速度/足端 CSV 和权重，**没有录像**；PR #153 也说明只有出现通过四向门槛的检查点才保存代表录像，而目前没有。[`scaled-flat-command-switching-gpu`](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-command-switching-gpu) 的 4 向录像同样没有逐帧判读记录。

判据：

1. 用同一份已发布权重在独立环境复跑 #126 的六条固定平地路线，导出每段录像，核对通过/失败、摔倒、完成步数、RMSE 与分段中位数是否复现。
2. 逐帧判读录像：前进中速是否有对角小跑节奏；右移左后足、左移右前足在画面上是持续拖地、短促碎步还是正常摆动；停步段是否有连续碎步；机身是否抖动或倾斜。
3. 把画面观察与逐足 CSV 的接触帧、摆动高度、支撑期足端水平滑速对照，区分**画面所见**、**数据支持**与**推测**。

## 运行配置

| 项 | 值 |
| --- | --- |
| 复核源码 | `main` `9479af4`（发布实验标签 `scaled-flat-foot-slip-cpu` 为 `028f5ab`；`tools/run_scaled_flat_ppo.py` 两者内容一致，仅换行符差异） |
| 权重 | `slip-05/policy-0030.pt`，SHA-256 `286b793956f50713623e5123162eb19713a6ff815bfc64f3b773ea24c42b42ed`，来自 [`scaled-flat-foot-slip-cpu`](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-foot-slip-cpu) |
| 环境 | Windows 11 / Python 3.13.14 / MuJoCo 4.1.0 / torch 2.15.0+cpu / ffmpeg 9.1 / Menagerie `79a68d43…`；桌面会话 OpenGL |
| 路线 | `tools/run_scaled_flat_ppo.py` 的六条固定序列（1 s 停 + 6 s 运动 + 1 s 停；restart 与 change-direction 各多一段运动与停步），控制周期 20 ms |
| 录像 | `tools/review_flat_gait.py` 为每个控制步渲染一帧侧视（azimuth 115°, elevation −16°），960×540、50 fps、libx264 |

复跑命令（`go2_stride` 由 `uv sync --locked` 提供）：

```bash
uv run --locked python tools/review_flat_gait.py \
  --checkpoint /path/slip-05/policy-0030.pt \
  --output /tmp/go2-gait-review \
  --published-summary /path/replay/slip-05-policy-0030/summary.json
python gait_analysis.py /tmp/go2-gait-review /tmp/go2-gait-review/gait-summary.json
```

`gait_analysis.py` 与全部原始产物在 [`scaled-flat-gait-independent-review`](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-gait-independent-review)。分析方法：按 20 ms 控制步对齐足端 CSV；「完整摆动」沿用评分器定义（两次接触之间至少 3 个连续无接触帧）；摆动高度取无接触帧足端球心 `center_z_m` 的 P95（接地时约 0.018 m）；支撑滑速取相邻两个接触帧球心世界 XY 位移除以 0.02 s 的中位数；机身起伏取 `base_z_m` 极差、倾斜取 `proj_gravity_z` 最小值。

## 结果

### 1. 六条路线逐条复现

| 路线 | 发布 | 独立复跑 | 完成步数 | 摔倒 | 最大 rollout 数值差 | 最大分段中位数差 |
| --- | --- | --- | --- | --- | --- | --- |
| forward | 通过 | 通过 | 400/400 | 否 | 1.70e−7 | 1.42e−7 |
| backward | 通过 | 通过 | 400/400 | 否 | 3.17e−6 | 6.48e−6 |
| left | 通过 | 通过 | 400/400 | 否 | 7.30e−8 | 6.92e−7 |
| right | 未通过 | 未通过 | 400/400 | 否 | 2.28e−8 | 1.59e−6 |
| restart | 通过 | 通过 | 750/750 | 否 | 6.84e−7 | 8.01e−7 |
| change-direction | 未通过 | 未通过 | 750/750 | 否 | 7.13e−8 | 1.59e−6 |

六条 `pass`、`fell`、逐段 `pass` 完全一致，最大数值偏差 6.5×10⁻⁶。逐帧 CSV 与发布版不是逐字节相同（Windows/Ubuntu 浮点文本与换行差异），但 `forward.csv` 各列最大绝对差为 `meas_wz_rad_s` 1.18×10⁻⁶，其余 ≤ 6×10⁻⁷。因此下面观察到的步态差异不是跨平台复放误差。

### 2. 逐足指标（6 s 运动段，300 个控制步）

| 路线 | 足 | 接触帧占比 | 完整摆动 | 摆动 P95 高度 (m) | 支撑滑速中位 / P95 (m/s) | 机身高度极差 (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| forward | FL | 0.573 | 54 | 0.0388 | 0.143 / 0.629 | 0.0067 |
| forward | FR | 0.593 | 55 | 0.0398 | 0.154 / 0.619 | |
| forward | RL | 0.803 | **8** | 0.0238 | 0.193 / 1.026 | |
| forward | RR | 0.707 | 35 | 0.0258 | 0.196 / 0.760 | |
| backward | FL/FR/RL/RR | 0.517–0.610 | 35–43 | 0.0417–0.0532 | 0.100–0.233 | 0.0441 |
| left | FL | 0.843 | 8 | 0.0263 | 0.144 / 0.803 | 0.0059 |
| left | FR | 0.837 | **4** | 0.0245 | 0.108 / 0.666 | |
| left | RL | 0.793 | 14 | 0.0263 | 0.161 / 0.441 | |
| left | RR | 0.537 | 44 | 0.0426 | 0.138 / 0.581 | |
| right | FL | 0.540 | 50 | 0.0336 | 0.044 / 0.250 | 0.0229 |
| right | FR | 0.647 | 50 | 0.0452 | 0.384 / 0.591 | |
| right | RL | **0.997** | **0** | 0.0245（仅 1 帧离地） | **0.300** / 0.954 | |
| right | RR | 0.713 | 32 | 0.0308 | 0.100 / 0.690 | |

零指令段（每条 1 s / 50 步）实测平移速度中位数 0.024–0.081 m/s，而**每只足在每段仍有 5–8 次完整摆动**，机身高度极差 0.006–0.028 m。

### 3. 录像判读

- **前进**：[四帧对照](assets/scaled-flat-gait/forward-trot-frames.png) 显示机身水平、高度稳定，无可见俯仰或抖动；近侧前腿有清楚抬起—前摆—落地变化，但后腿（尤其左后）始终低伏，画面上看不到明显腾空。数据与此一致：前足 54/55 次摆动、P95 抬升约 39 mm，左后足仅 8 次、约 24 mm、80.3% 时间接地。单一侧视无法确认对角两腿是否严格同相，**不能据此认定形成了节奏清楚的对角小跑**。[6 s 拼图](assets/scaled-flat-gait/forward-motion-sheet.png) 的机身高度同样稳定。
- **右移**：[四帧对照](assets/scaled-flat-gait/right-drag-frames.png) 中机身低蹲、四腿向外撇；画面左侧的后腿在相隔 0.08 s 的四帧里角度与相对机身位置几乎不变，是**被身体带着横向拖行**而不是「支撑—抬起—前摆」。[6 s 右移拼图](assets/scaled-flat-gait/lateral-motion-sheet.png) 显示整段维持同一低蹲姿态。数据：左后足 299/300 帧接地、完整摆动 0、支撑滑速中位 0.300 m/s，与 #148 的定量结论一致。这是 `GOAL.md` 明确要排除的拖脚/滑移。
- **左移**：虽然路线判定通过，画面与数据都显示强烈不对称——只有右后足 44 次摆动，右前足仅 4 次且 83.7% 时间接地、滑速中位 0.108 m/s（与 #148 记录的 0.108 完全一致）。低蹲姿态与右移相近。
- **后退**：四足摆动 35–43 次、较对称，但机身高度极差 0.044 m，是前进的约 7 倍，录像可见更明显的上下起伏。
- **停步**：[零指令段拼图](assets/scaled-flat-gait/stop-shuffling.png) 可见腿仍在反复抬起/落下，配合每足每段 5–8 次完整摆动，是**连续碎步**，而非静止站立。这与 #126 里「零指令仍有碎步」的记录一致。
- **落脚稳定性**：所有运动段支撑滑速中位 0.044–0.384 m/s、P95 最高 1.18 m/s；正常支撑期足端本应近似静止，这些数值表明存在普遍滑移，不只是右移单条路线。机身 `proj_gravity_z` 最小值 ≤ −0.9997，即几乎无可见倾斜/抖动；这一项在画面与数据上都**没有**发现问题。

## 结论

1. **复现成立**：这份已发布权重在独立 Windows CPU 环境的六条固定路线、速度/足端轨迹与评分全部复现（最大数值偏差 6.5×10⁻⁶），因此后续判断可信。
2. **定量 4/6 不等于自然步态达标**。评分器的运动段门槛是每足 6 s 内至少 2 次完整摆动；`left` 以右前足 4 次摆动、83.7% 接地通过，`forward` 以左后足 8 次摆动、80.3% 接地通过。`GOAL.md` 要求的对角小跑节奏、无拖脚滑移、停步无碎步，在这份权重上都没有达成。右移左后足持续拖行与零指令碎步是画面和数据共同支持的可复现问题；后退时更大的机身起伏也有数据支持。
3. **机身姿态不是当前瓶颈**：高度与倾斜在画面、轨迹上都稳定，机身抖动这一项未被观察到。后续算力更值得投在抬脚/摆动对称性与停步约束上，而不是先处理姿态抖动。
4. **适用条件**：仅针对 `slip-05/policy-0030.pt` 这一份权重、平地固定指令序列、单侧视摄像机。没有涉及坡面/台阶/障碍、held-out 地形、实时遥控或持续大杆量；`GOAL.md` 的「控制权归操作者」与跨地形验收仍由 #27 负责。

**边界与待验证**：侧视相机会遮挡远侧腿，对角同相性不能由本轮录像确认，需要多视角或接触相位分析；「完整摆动」按评分器的短时离地定义，一次 40 ms 抬脚也计入，判据本身偏松；摆动高度与滑速基于足端碰撞球心，不等同于真实足垫接触点。若后续出现通过四向门槛的新候选，应先用同一套 `tools/review_flat_gait.py` 复跑并判读录像，再决定是否进入 #26 的地形课程与 #27 的独立验收。

## 产物

- 6 段 960×540 侧视 MP4、12 份速度/足端 CSV、`summary.json` / `comparison.json` / `gait-summary.json`、全部拼帧图与 `gait_analysis.py`：[`scaled-flat-gait-independent-review`](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-gait-independent-review)
- 仓库内复跑入口 `tools/review_flat_gait.py` 与回归测试 `tests/test_review_flat_gait.py`；关键判读图见 `docs/experiments/assets/scaled-flat-gait/`。
