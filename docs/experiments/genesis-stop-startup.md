# 保留开场动作的站停对照

[#265](https://github.com/Mtrya/go2-stride/issues/265) 核对 #261 的站姿修正为何在全程非零指令均超出修正范围的情况下仍丢失 55 mm 清障。#261 的开场归零阶段已经留下不同的机身状态。Ross 等指出动作会改变后续观测，本轮用同一权重保留首次移动前的基础动作，并逐帧检查首次归零前的物理状态。 [#261](genesis-stop-local.md) · [Ross 等](https://proceedings.mlr.press/v15/ross11a.html)

## 配置与复跑

Ubuntu CPU、MuJoCo 4.1.0、20 ms 控制周期。读取 #261 训练的窄修正检查点，冻结其基础与站姿两个分支。比较基础、原 4% 修正、首次接到修正范围外的指令后才启用修正，以及每次进入近零区间后再等待 1.0 s 才启用。后两组用 0.24 s 平滑渐入，收到范围外指令立即按原动作执行。操作者指令原样输入两个分支。本轮复用 Genesis 训练权重做确定性回放。

回放包括 #261 的 55 条开发路线。对照保留主动停步、末两秒四足接地和残速、两档右转、再起步和足端清障判据。极端满杆与常规结果分开核对。55 mm 场景在基础和首次移动后启用组分别录制。预留地形继续用于最终验收。

从 #261 归档取 `narrow.pt`，与本轮归档中的回放脚本和校验清单放在同一目录。 [#261 归档](https://github.com/Mtrya/go2-stride/releases/tag/genesis-stop-local-cpu)

```bash
git switch --detach 0702b86ea5c61efa391d20b96614f5bddee425d6
input=/path/to/fixture
scratch=$(mktemp -d)
(cd "$input" && sha256sum -c weights-sha256.txt)
MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 uv run --locked --extra genesis python "$input/run.py" "$input" "$scratch/result" --video
python /path/to/audit-stop-target.py "$scratch/result" > "$scratch/mujoco-audit.jsonl"
python /path/to/summarize-stop-target.py "$scratch/result" "$scratch/mujoco-audit.jsonl" --startup
python /path/to/audit-genesis-stop-startup.py "$scratch/result" /path/to/genesis-stop-local
python /path/to/audit-go2-gait-phase.py "$scratch/result"
```

## 结果

104 项测试通过、2 项跳过。32 条小样本和 220 条正式回放均产生足端、速度和动作轨迹。基础与始终修正组各 55 条速度 CSV 与 #261 对应组逐字节一致。两种保留开场组在 55 mm 路线归零前的 481 帧，与基础的机身、足端和动作逐帧一致。 [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47478433714)

| 方案 | 平地六秒停稳 | 右转运动 | 右转后首秒 | 地形首秒 | 地形六秒停稳 | 开发地形通过 | 长停后再前进 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 基础 | 0/31 | 4/6 | 0/6 | 0/10 | 0/10 | 10/10 | 2/2 |
| 始终修正 | 31/31 | 3/6 | 6/6 | 10/10 | 10/10 | 9/10 | 2/2 |
| 开场后启用 | 31/31 | 3/6 | 6/6 | 10/10 | 10/10 | 10/10 | 2/2 |
| 开场后启用并延时 1 s | 31/31 | 4/6 | 0/6 | 0/10 | 10/10 | 10/10 | 2/2 |

基础和两组保留开场动作均在 7.00 s 全足越过末障。开场后启用组在 55 mm 延长回放归零后一秒的平移速率中位数为 0.00194 m/s，基础为 0.10707 m/s。抽看的两段 55 mm 录像各 133 帧，均显示全足越过末障和机身低伏通过，图像与轨迹吻合。开场后启用组在前进后和后退后短停接 −0.40 rad/s 时，实测 −0.270 和 −0.272 rad/s，右后足均零次完整摆动。加入 1 s 延时使这两段保留基础的 2 次及 1 次摆动，但归零首秒常超限。

两组保留开场动作仍未通过常规正负三轴组合和 −0.50 m/s 后退。近零阶梯 +0.02 m/s 前进实测约 −0.001 m/s，+0.03 rad/s 左转实测约 +0.002 rad/s。负向三轴满杆均约 4.46 s 摔倒。最终候选仍需验证完整步态、操作者持续控制、预留地形及真实手柄操作。

## 结论

在这批开发回放中，保留开场动作足以恢复 55 mm 清障，也可以把停稳保留在同一策略组合里。1 s 延时能保住短停后的原运动，却失去首秒停步。后续应比较能补充右后足摆动的偏航动作，并以同一开场和站停对照复核其实际影响。本轮冻结权重和时序修正供实验回放。

归档 SHA-256 为 `bee886986ddade9c4a5540dd1be4d6d1d8b7f7ef8a512adc1c539adb95d2bc4c`。 [轨迹、配置、复算与录像](https://github.com/Mtrya/go2-stride/releases/tag/genesis-stop-startup-cpu)
