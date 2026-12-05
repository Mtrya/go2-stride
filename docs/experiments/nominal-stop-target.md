# 运动后名义站姿的配对回放

[#255](https://github.com/Mtrya/go2-stride/issues/255) 检查从运动后状态平滑回到名义关节角，能否抑制停止后的碎步并保住地形路线与再起步。#253 已经增加运动后归零采样，但相同教师的标签仍包含小幅反复摆腿。Ross 等指出控制动作会改变后续观测分布，因而在两份策略各自产生的同一物理前缀上做配对。Quadruped-PyMPC 站起时使用关节位置插值，启发这里用平滑过渡做站停对照。 [#253 结果](genesis-stratified-stop.md) · [Ross 等](https://proceedings.mlr.press/v15/ross11a.html) · [Quadruped-PyMPC](https://github.com/iit-DLSLab/Quadruped-PyMPC/blob/main/ros2/console.py)

## 配置与判据

Ubuntu CPU、锁定的 MuJoCo、20 ms 控制周期。两份运动策略为 #243 拼接教师与 #253 第 2 轮停步采样 Actor。每份策略各比较原动作、0.24 s 和 0.50 s 名义站姿插值。精确全零指令出现且之前有非零运动时，从上一个控制步的有界动作平滑过渡到零动作，即部署配置的名义关节角；随后保持到指令再次非零。起步前静止和每个非零指令都由相应冻结策略产生动作。本轮只验证训练标签来源，回放中可观测的插值阶段由指令历史决定。

27 条开发平地指令和十个开发地形，后者分别用原时长与 6 s 末段归零。平地主要比较延长归零，保留部分原有 1 s 中间停歇，增加右转或后退后六秒归零与同样的前进再起步。首次归零前逐帧核对三组速度、位置、足端接触和动作一致。首秒看 0.5–1.0 s 的平移与绝对偏航残速中位数，沿用 ≤0.08 m/s、≤0.10 rad/s。六秒静止需无摔倒，至少连续 0.50 s 四足触地且平移、绝对偏航速率分别 ≤0.02 m/s、≤0.03 rad/s，末两秒还需四足触地占比 ≥95%、无完整摆动、净平移 ≤0.02 m，并满足相同的残速中位数判据。用原命令跟踪、足端摆动和清障判据复核恢复运动与路线保持。预留地形继续留作最终验收。

从 #241 取教师四份权重，从 #253 取 `training/stop-stratified-2.pt`。把权重与 `run.py`、`yaw_replay.py` 和校验清单放入同一目录。 [教师来源](terrain-yaw-handoff.md) · [学生来源](https://github.com/Mtrya/go2-stride/releases/tag/genesis-stratified-stop-cpu)

```bash
git switch --detach 4dddb5da33aabac271834abe275ee0050a5a164f
input=/path/to/fixture
scratch=$(mktemp -d)
(cd "$input" && sha256sum -c weights-sha256.txt)
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 uv run --locked python "$input/run.py" "$input" "$scratch/result" --video
python /path/to/audit-stop-target.py "$scratch/result" --previous /path/to/genesis-stratified-stop > "$scratch/audit.jsonl"
python /path/to/summarize-stop-target.py "$scratch/result" "$scratch/audit.jsonl"
```

## 结果

后台作业 91 项通过、15 项跳过。小样本 24 条和正式 282 条回放均完成，正式回放无摔倒。正式六组各执行 47 条回放，同一运动策略的三组首次归零前速度、位置、触地与动作 CSV 完全一致。与 #253 上一作业相比，20 条原地形基线的路线结果一致，逐帧数值存在差异。55 mm 障碍处教师和学生的接触标记分别有 5 帧足端记录与 33 帧足端记录不同。下表使用本轮同期对照。 [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47464584027)

| 运动策略与停步动作 | 平地六秒组首秒 | 平地六秒停稳 | 六项右转运动 | 六项右转后首秒 | 地形首秒 | 地形六秒停稳 | 原地形通过 | 六秒后再前进 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 教师原动作 | 26/27 | 0/27 | 6/6 | 6/6 | 10/10 | 0/10 | 10/10 | 2/2 |
| 教师 0.24 s | 26/27 | 27/27 | 6/6 | 6/6 | 5/10 | 10/10 | 10/10 | 2/2 |
| 教师 0.50 s | 22/27 | 27/27 | 6/6 | 6/6 | 3/10 | 10/10 | 10/10 | 2/2 |
| 学生原动作 | 1/27 | 0/27 | 6/6 | 0/6 | 0/10 | 0/10 | 9/10 | 2/2 |
| 学生 0.24 s | 26/27 | 27/27 | 4/6 | 6/6 | 8/10 | 10/10 | 9/10 | 2/2 |
| 学生 0.50 s | 15/27 | 27/27 | 4/6 | 5/6 | 5/10 | 10/10 | 9/10 | 2/2 |

所有插值的 37 个六秒段在末两秒的四足触地占比都达到 95%。站姿 −0.40 rad/s 右转后，两种插值对两份运动策略都达到四足持续触地，末两秒四足各 0 次完整摆动。同期原动作两组的末两秒四足同时触地占比均为零。录像抽帧中，0.50 s 学生在归零初期明显压低机身，约 9.5–13 s 站姿稳定，13 s 后恢复前进。四份录像各 250 帧，帧率 12.5 Hz，覆盖 0–20 s。 [回放和录像](https://github.com/Mtrya/go2-stride/releases/tag/nominal-stop-target-cpu)

学生两种插值都丢掉前进或后退经 1 s 停歇后开始的 −0.40 rad/s 右转，增加一个前进后 +0.25 rad/s 左转通过。学生 0.24 s 的两条退步路线仍测到 −0.273 和 −0.269 rad/s，但右后足完整摆动从 4 和 5 次各降为 1 次。教师 0.24 s 丢掉后退经 1 s 停歇后的 +0.40 rad/s 左转，横移误差中位数略高于 0.10 m/s。学生 55 mm 障碍的原路线和延长路线都未清障。即便延长时末段可以站稳，该路线仍未通过。

## 结论

名义站姿能为持续零指令提供比原冻结动作更稳定的目标。在测试的两种时长中，0.24 s 在学生和地形首秒更有利，适合作为 Genesis 配对回放的第一候选。需要在新训练前核对两端停止过程，并处理短停后右转退步。现有证据来自外部动作插值，单一 Actor 习得这些能力、预留地形与手柄操作仍待检验。

原始归档 SHA-256 为 `19bd55e1d70809a7b93e1d3dce27d7134d27aecb2172ace06c90342a00d92f8b`。 [回放、审计脚本与录像](https://github.com/Mtrya/go2-stride/releases/tag/nominal-stop-target-cpu)
