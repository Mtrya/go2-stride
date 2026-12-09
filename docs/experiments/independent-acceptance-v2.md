# 前视 v2 阶段 C 独立验收（#492 第 1–3 项）

[#492](https://github.com/Mtrya/go2-stride/issues/492) 要求以未修改的套件独立复核当前 v2 候选，并在同一权重上做前视因果消融。本记录给出第 1–3 项的独立结果；第 4 项（`go2-demo` 标记与预设发布）不满足启动条件，本次不执行。

## 问题与判据

1. 发布权重与记录是否匹配：核对 SHA-256，独立复跑开发集 17 项与 `stairs-down`、`sprint-stop`；
2. 当前候选是否达到主交付：看通过数、失败原因、轨迹指标和三视角录像，重点核查真静止、蹲起、步态、120 mm 台阶、离散障碍与真崎岖地形；
3. 前视是否产生触前因果收益：同一阶段 C 权重上比较真实前视与 `--flat-forward-height` 平地遮蔽，并用纯本体 v2 对照。

开发集达标后才使用预留集；本次开发集未达标，因此没有运行 held-out，保留其最终验收用途。

## 运行配置

- 代码：`efb5a4aa08c2618b560827ddf45c3e2a2990b6d6`，从 `https://github.com/Mtrya/go2-stride` 新克隆；工作副本无本地改动。
- 环境：Windows，`uv sync --locked`；Python 3.13.14、MuJoCo 4.1.0、NumPy 2.5.5、Torch 2.15.0+cpu。
- 前视候选：[go2-509-stage-c](https://github.com/Mtrya/go2-stride/releases/tag/go2-509-stage-c) 的 `policy-0900.pt`，SHA-256 `779946f96e9cba1efa4dfa6efe12b1a236355dddee6149cc5a6ee4b37f80223b`，与发布记录一致。
- 纯本体对照：[go2-491-stage-b](https://github.com/Mtrya/go2-stride/releases/tag/go2-491-stage-b) 的 `pv2b-policy.tar.gz` 中 `policy-1000.pt`，SHA-256 `285e339da6673321c0065da1f796502ffcc7416d20b5fd30754d5eb2d9edea9c`，与 #492 评论一致。
- 命令：

```sh
uv run --locked python tools/eval_acceptance.py policy-0900.pt dev --split dev --no-video
uv run --locked python tools/eval_acceptance.py policy-0900.pt extra --split dev \
  --case stairs-down --case sprint-stop --no-video
uv run --locked python tools/eval_acceptance.py policy-0900.pt masked --split dev \
  --case stairs --case obstacles --case rough --case rubble --case stairs-down \
  --flat-forward-height --no-video
uv run --locked python tools/eval_acceptance.py policy-1000.pt pure-v2 --split dev \
  --case stairs --case obstacles --no-video
```

录像由同一评估入口的 `--video-out` 生成，三视角分别用相机方位角 0°、90°、180°；关键帧见 [assets/independent-acceptance-v2](assets/independent-acceptance-v2/)。完整录像、summary、轨迹和对照 CSV 见 [Release go2-492-independent-review](https://github.com/Mtrya/go2-stride/releases/tag/go2-492-independent-review)。证据包 SHA-256 `965e6a61e15c00562f10d176472d2529e0fbd0eeedcf27484c6102e676ba0120`。

## 结果

### 1. 开发集与补充诊断

独立复跑得到 **12/17**，与发布汇总逐组一致：站立 3/3、速度与方向 4/4、高度 0/1、地形 2/5、扰动 3/4、极端操作 0/1；补充 `ramp-platform` 通过。失败项仍是 `height`、`stairs`、`obstacles`、`rubble`、`push-forward`、`extreme`。

- `stairs-down`：只差 `descent/vx_rmse`（0.186），与发布记录一致。
- `sprint-stop`：通过。2.8 m/s 段的对角支撑约 0.40/0.46、腾空占比 0.12、平均步幅约 0.525 m；该段前向 RMSE 为 0.505 m/s，仍在套件阈值内。最后停步四足着地 100%、抬脚 0 次。
- 真静止：最后 1 s 机身水平速度 RMS 0.0028 m/s、偏航 RMS 0.0002 rad/s、四足同时着地 100%、关节速度 RMS 0.010 rad/s；三视角录像可见四足落地，未看到原地跺脚。

### 2. 三视角步态与地形判读

- **蹲起**：`height` 失败，蹲下段高度 RMSE 0.0798 m，低姿行走 0.0871 m。0.16 m 蹲下指令的三视角关键帧与常规站立几乎相同，看不出明显下降；这与指标一致。
- **步态**：0.4 m/s 的对角支撑约 0.28/0.26，摆动脚低净空比例 0.983；0.9 m/s 对角支撑约 0.37/0.35；2.0 m/s 腾空占比 0.02，2.8 m/s 腾空占比 0.12。录像中 0.4–0.9 m/s 可见足端贴近地面的摆动，支持发布记录对低速拖步的担心；高速段有更长跨步和少量腾空。
- **120 mm 台阶**：台阶前停住，路线与清障均失败；三视角可见机器人停在首级台阶前，没有完成攀爬。
- **离散障碍**：独立运行路线完成，并在 12.02 s 首次满足四足完全越过最后障碍边缘；但结束站立仍然失败，整项不通过。发布的 0900 汇总记为 `all_feet_clearance`，与本次不同，原因见下节。
- **真崎岖地形**：`rough` 通过，地形停步四足着地 100%、抬脚 0 次；录像可见四足在连续起伏上交替接触，机身保持姿态。`rubble` 仍失败。

### 3. 与发布原始轨迹的差异

下载发布 `v2c-dev.tar.gz` 中 `v2c-dev-0900/obstacles` 后逐行比较：两份 `feet.csv` 时间步一致，前约 6 s 的足端 X 坐标几乎逐点相同；从 6.12 s 开始出现 0.1 mm 级差异，6.94 s 超过 1 mm，10.38 s 超过 1 cm，11.76 s 超过 5 cm。独立完成运行末 RR 足中心 X=2.588 m，发布运行为 2.396 m；最后障碍远边 X=2.458 m、足球半径 0.022 m，因此清障判据在独立运行翻转。两者都未完成稳定结束站立，`obstacles` 总判据均为失败。

这说明同一权重和同一冻结场景在 Windows 与发布运行平台上存在后期接触/积分差异；最终验收应固定平台并保存原始轨迹，不能只比较汇总的通过数。

### 4. 前视因果消融

同一阶段 C 权重、同一开发集场景与指令：

| 用例 | 真实前视：首触 / 触前最大离地 | 平地遮蔽：首触 / 触前最大离地 | 结果变化 |
| --- | --- | --- | --- |
| `stairs` | 1.550 s FL / 62.8 mm | 1.338 s FL / 21.5 mm | 真实臂未摔倒但未过路线；遮蔽臂摔倒且未完成 |
| `obstacles` | 1.260 s FR / 86.3 mm | 1.110 s FL / 21.5 mm | 真实臂路线完成；遮蔽臂未完成路线 |
| `rough` | 1.262 s FR / 45.5 mm | 1.366 s FL / 17.0 mm | 真实臂通过；遮蔽臂失败 |
| `rubble` | 1.278 s FR / 38.5 mm | 1.364 s FL / 17.0 mm | 两臂均失败，遮蔽臂相位更不稳 |
| `stairs-down` | 只差 `descent/vx_rmse` | 另差 `descent/vy_rmse` | 两臂都未完成该项 |

遮蔽后触前离地降到 17–21.5 mm，首次接触提前 150–210 ms；`rough` 从通过翻为失败，台阶臂摔倒，障碍臂丢失路线。该独立复跑支持发布记录的因果结论：前视改变了首次接触前的抬脚幅度与时机。

纯本体 v2 `policy-1000` 在台阶上首触 0.978 s、触前最大离地 64.4 mm，障碍上首触 0.764 s、触前最大离地 64.4 mm；两用例路线均失败。本次独立运行中纯本体臂在台阶首触后没有摔倒，而发布记录写了摔倒；触前高度和提前接触的观察仍一致。前视的收益主要在接近时机和位置，而不是单纯抬得更高。

## 结论

- 发布权重、SHA-256和 12/17 开发集结果可独立复现；候选身份与主要指标可信。
- 主交付仍未达标：高度跟踪、120 mm 台阶、离散障碍、块状地形、前推扰动、极端输入和 0.4 m/s 拖步都仍有明确缺口。因此 **不移动 `go2-demo` 标记**，#492 第 4 项不启动。
- 探索 2 的前视因果证据成立：真实前视在首次接触前显著改变抬脚与时机，但真实前视臂仍未通过台阶和障碍，瓶颈是地形通过能力而非感知未接入。
- 后期轨迹对平台敏感；后续最终验收需要固定运行环境并发布原始轨迹。
- #523 已以负结果关闭：stairs-only 门控只有 10/17，台阶无摔倒但停在第二级附近，路线仍未完成；其[记录](stairs-only-progress-gate.md)建议扫描 #519 检查点寻找稳定完成台阶的权重。新候选发布后再回到 #492 复核。

## 产物

- [Release go2-492-independent-review](https://github.com/Mtrya/go2-stride/releases/tag/go2-492-independent-review)：录像、summary、轨迹、触前对照与发布轨迹对照。
- [触前指标汇总](assets/independent-acceptance-v2/pre-contact-summary.csv)
- [障碍清障差异](assets/independent-acceptance-v2/obstacles-clearance-comparison.csv)
- [三视角关键帧](assets/independent-acceptance-v2/)

## 2026-12-09 追加复核：#543 policy-1600

按 #492 的最新指示，对 #543 的 `policy-1600.pt` 做独立复核（Colab T4，当前 main，未修改验收套件）。

- 权重 SHA-256 `55b53f23a5baa563ed9b1737c57d298613beb411aa1a262802b3c4aef3a19f76`，与 Release `go2-543-long-budget` 一致。
- **开发集 14/17**：站立 3/3、速度/方向 4/4、高度 0/1、地形 3/5、扰动 4/4、操作 1/1；失败 `height`、`stairs`（仅 `right-oblique/vx_rmse`）、`obstacles`（`terrain-stop`）。相比 #543 报告的 13/17 多过 `low-friction`，其余一致。
- **预留集 12/17**：失败 `height`、`stairs`、`obstacles`、`rubble`、`push-forward`。
- **诊断项**：`stairs-down` 与 `sprint-stop` 均通过。
- **视觉复核**：`stairs` 失败段三视角录像显示连续的 2–2.5 Hz 对角小跑，平地入台阶、连续登顶、平台继续行走；抬脚充分，无踢台阶、拖脚、滑移或摔倒，机身在登梯时有自然俯仰、平台恢复水平。失败更像斜向速度跟踪未达阈值，而非步态/接触异常（推测）。录像未覆盖 terrain-stop 窗口，停步结论来自逐帧指标（四足着地 100%、抬脚 0、速度 RMS 0.0035）。
- **结论**：未发现退化；开发集比报告多 1 项，预留集与诊断项一致。已将 `go2-demo.json` 标记加到 `go2-543-long-budget`（并把该 Release 从 prerelease 改为正式 release，否则 `resolve_latest` 会跳过）；无参数 `uv run --locked go2-demo` 解析到该权重，`preset_checkpoint` 下载与 SHA 校验通过。剩余 `stairs/right-oblique` 由 #552 跟进，`height`/`obstacles` 等仍开放。
