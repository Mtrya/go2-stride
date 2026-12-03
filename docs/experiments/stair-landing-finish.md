# 45 mm 台阶的结算线与后足落地

[Issue #90](https://github.com/Mtrya/go2-stride/issues/90) 检查较早的机身结算是否截断了后足落地采样。上轮从 x = 2.86 m 的平台起点给 0.34 m/s 指令，两只后足球都越过了平台远端，回合在 x = 4.06 m 结算时仍未观测到后足在下方支撑。 [上一轮平台起点诊断](stair-platform-start-exposure.md)

## 配置

提交 `7c5b1699fe7ba549e7ddc0fc1cfaf8132d2926e8` 使用 Ubuntu CPU、Genesis 1.5.0 和锁定依赖。两组使用相同的平衡采样权重 `training/policy-0150.pt`，SHA-256 为 `905fb30e3d54d19b11977a431b18b70c7faaba803840145823c389e29e477f21`。地形为同一 45 mm 开发台阶，平台远端在 x = 3.61 m。唯一设置差异是平台外结算距离 0.45 m 或 0.75 m，对应 x = 4.06 m 和 4.36 m。

每组均回放地面和两个平台起点，并各给 0.34 和 0.50 m/s 的前向指令。先保持 0.60 s 零指令，再保持所选前向速度。按 20 ms 控制步在重置前采样。球后缘完全越过平台、球底不高于 0.03 m、足端竖向净接触力大于 1 N 时记为下方支撑。两组使用固定权重，无 PPO 更新。

GitHub Actions 先复现 #86 的 2.10 s 主条件、两只前足下方支撑和后足过线。基线通过后，同一作业自动启动延长组。配对校验要求原结算前的控制指令相同，机身与四足逐帧坐标差不超过 0.1 mm。 [自动运行与校验](https://github.com/Mtrya/go2-stride/actions/runs/47131077935) · [源权重](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-balanced-commands)

```bash
source=/path/to/rough-terrain-balanced-commands/training/policy-0150.pt
archive=/path/to/stair-landing-finish
scratch=$(mktemp -d)
for clearance in 0.45 0.75; do
  uv run --locked --extra genesis python "$archive/measure.py" "$source" \
    "$archive/rough-terrain-balanced-commands.toml" "$scratch/clearance-$clearance" "$clearance"
done
```

## 结果

基线通过复现检查，延长组自动接续，两组各完成六个条件。主条件在原结算前共有 106 帧，包含初始帧。机身和四足坐标在共同前缀中的最大差为 0。两组前足在下方首次支撑的时间均为左前 1.74 s、右前 1.84 s。

| 起点 X | 指令 | 0.45 m 结算 | 0.75 m 结算 |
| --- | ---: | --- | --- |
| 0 m | 0.34 m/s | 5.74 s 出侧界 | 5.74 s 出侧界 |
| 0 m | 0.50 m/s | 6.22 s 出侧界 | 6.22 s 出侧界 |
| 2.86 m | 0.34 m/s | 2.10 s 到结算线 | 2.24 s 失稳或数值终止 |
| 2.86 m | 0.50 m/s | 1.80 s 失稳或数值终止 | 1.80 s 失稳或数值终止 |
| 3.21 m | 0.34 m/s | 1.22 s 失稳或数值终止 | 1.22 s 失稳或数值终止 |
| 3.21 m | 0.50 m/s | 1.14 s 失稳或数值终止 | 1.14 s 失稳或数值终止 |

在主条件中，0.75 m 延长组越过旧线后多获得 7 个控制步，机身最远到 x = 4.138 m，仍未到 x = 4.36 m。两个结算设置共十二条回放均未记录后足下方支撑。现有终止标记合并了跌倒判据和数值异常，需要另查末段状态才能细分原因。

原结算确实截断了此权重的一小段离台轨迹。把线后移至 4.36 m 后，回合在后足下方支撑前已终止，因此仅延后结算在这组起点和权重下仍采不到完整落地。 [成对轨迹、配置与复跑脚本](https://github.com/Mtrya/go2-stride/releases/tag/stair-landing-finish-cpu) · [主训练 #26](https://github.com/Mtrya/go2-stride/issues/26)
