# 阶段 C 前视 vs 平地遮蔽

[#514](https://github.com/Mtrya/go2-stride/issues/514) 执行 [GOAL.md](../../GOAL.md) 探索 2 与 [#492](https://github.com/Mtrya/go2-stride/issues/492) 第 3 项：在同一权重、同一场景与指令下，对比真实前视高程与平地遮蔽（`--flat-forward-height`，把 Actor 的前视高度替换为机身下方地面高度），检查前视是否真的改变触前步态和通过率。

## 问题与判据

- 真实前视与平地遮蔽臂在 `stairs`、`obstacles`、`rough`、`rubble`、`stairs-down` 上的通过数和失败原因是否不同；
- 差异是否出现在触前：首次接触时间、首次接触足、接触前 0.5 s 内该足的摆动离地高度；
- 若两臂无差异，记录为“前视未被使用或输入等价”的负结果。

## 方法

- 权重：阶段 C `policy-0900`（[go2-509-stage-c](https://github.com/Mtrya/go2-stride/releases/tag/go2-509-stage-c)，SHA-256 `779946f96e9cba1efa4dfa6efe12b1a236355dddee6149cc5a6ee4b37f80223b`）。
- 真实前视臂：直接复用 #509 的 `--split dev` 结果（开发集种子 4919），`stairs-down` 用同一权重的补充诊断。
- 遮蔽臂：Colab 单 T4，`tools/eval_acceptance.py ... --split dev --case stairs --case obstacles --case rough --case rubble --case stairs-down --flat-forward-height --no-video`。
- 触前指标：从 `feet.csv` 取首次接触足在 `[t_contact - 0.5 s, t_contact)` 内的 `clearance_m`，报告摆动样本的最大值与均值；`clearance_m` 是足端相对当地地面的高度。

## 结果

| 用例 | 真实前视 | 平地遮蔽 | 首次接触（真实 / 遮蔽） | 触前摆动离地最大（真实 / 遮蔽） |
| --- | --- | --- | --- | --- |
| `stairs` | 失败：`route`、速度跟踪 | 失败：**摔倒**、`incomplete`、`route` | 1.55 s FL / 1.34 s FL | **62.8 / 21.5 mm** |
| `obstacles` | 失败：速度跟踪、结束站立；路线完成 | 失败：速度跟踪、**未完成路线** | 1.26 s FR / 1.11 s FL | **86.3 / 21.5 mm** |
| `rough` | **通过** | 失败：`approach/vx_rmse` 等 | 1.26 s FR / 1.37 s FL | **45.5 / 17.0 mm** |
| `rubble` | 失败：停步站立、斜向跟踪、路线 | 失败：更多相位、结束站立不稳 | 1.28 s FR / 1.36 s FL | **38.5 / 17.0 mm** |
| `stairs-down` | 只差 `descent/vx_rmse`（0.186） | 另差 `descent/vy_rmse`（0.166） | — | — |

- 遮蔽臂在 `stairs` 上第 73 步（约 1.46 s）摔倒；真实前视臂跑满 695 步、无摔倒，但未到终点。
- `obstacles`：真实前视臂路线完成（`route_completed = True`），遮蔽臂路线失败。
- 遮蔽臂在四个地形上的首次接触足几乎都是 FL，触前离地只有 17–21 mm，接近擦地；真实前视臂先后用 FL/FR，触前离地 38–86 mm，抬脚时机更晚但幅度更大。
- `rough` 从通过翻成失败，`vx_rmse` 0.063 → 0.141。
- 纯本体 v2 阶段 B `policy-1000`（#491）在同一两用例上：`stairs` 0.98 s 首次接触后摔倒，`obstacles` 路线失败；接触前摆动离地最大 64.4 mm，与真实前视臂相当，但首次接触早 0.3–0.5 s。说明纯本体也会抬脚，缺的是前视带来的**接近时机/位置**，而不只是抬脚高度。

## 结论

- 前视信息确实被策略用于触前调整：遮蔽后首先失去的是抬脚高度（降至约 2 cm），首次接触提前 150–210 ms；在 120 mm 台阶上直接演变为摔倒，在离散障碍上丢掉路线，在真崎岖地形上从通过变为失败。这补齐了探索 2 的因果证据：前视的收益发生在首次接触之前，而不是通过后的反馈。
- 前视是必要但不充分：真实前视臂仍未通过 `stairs`/`obstacles`，说明当前瓶颈在策略对高台阶/高障碍的通过能力，而不是“没用上前视”。纯本体 v2 也能抬到约 64 mm，但接触更早、仍然摔倒，说明前视的收益主要在接近时机与位置，而不只是抬脚高度；下一步应优先补地形暴露或课程，而不是继续改感知结构。
- 局限：单权重、单开发集种子；首次接触足在两臂间可能不同，触前高度比较的是实际先接触的那只脚。`stairs-down` 两臂都只差下坡速度跟踪。

## 产物

- 遮蔽臂原始 CSV 与 `summary.json`：Release `go2-509-stage-c` 的 `v2c-masked.tar.gz`。
- 真实前视臂：`v2c-dev.tar.gz`、`dev-0900-summary.json`（同一 Release）。
