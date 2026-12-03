# 台阶后足局部净空惩罚的 CPU 对照

[Issue #74](https://github.com/Mtrya/go2-stride/issues/74) 检查只在前向摆动时生效的净空惩罚，能否改善 25 mm 开发台阶上右后足碰到末级后的通过。比较碰撞前的高度与运动方向、首次接触到分离的时间、右后足碰撞球完全越过前缘以及整条路线是否完成。同时用 45 mm 台阶、30 mm 障碍和平地检查退化。 [设计依据与 2 ms 接触证据](../research/rewards-sim2sim/stair-hind-foot-clearance-reward.md)

## 训练与回放

可选配置 `environment.stair_hind_clearance` 默认取 0。仅对有正向速度指令的台阶环境采样。比较后足球心正下方与前方一球半径处的地表高度。前方地表更高、后足正向前移且该步的竖向净接触力低于支撑判据时，惩罚球底低于前方地表加 10 mm 的距离，并乘截到 0–1 m/s 的实际前向足速。惩罚用训练侧地形真值，Actor 继续使用原观测。竖向净力对立面碰撞可能不敏感，末级碰撞单独用 MuJoCo 的物理接触对象辨认。

两组从同一平衡采样权重 `training/policy-0150.pt` 续训，SHA-256 为 `905fb30e3d54d19b11977a431b18b70c7faaba803840145823c389e29e477f21`。提交 `ea5fd0b5b24ec3db333ebf444e0388abb3bab2e7` 在 Ubuntu CPU 上使用 Genesis 1.5.0 和锁定依赖，种子 1、32 环境、24 步、40 次 PPO 更新，每组 30,720 条转移，学习率初值和上限均为 0.00005。唯一配置差异是惩罚权重 0 或 10，每 20 次更新保存一次。CI 还在真实 Genesis 地形上核对了低球底前移受罚以及支撑、停止和足够净空时的零成本。 [原始权重](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-balanced-commands) · [实训、回放及 Genesis 测试](https://github.com/Mtrya/go2-stride/actions/runs/47113932005)

用发布归档中的 TOML 复训。归档同时包含曝光统计包装、三个开发场景的生成参数、`cross.json` 指令序列及 2 ms 足端碰撞采样代码。场景复建和评估入口见原台阶诊断。五份权重均用同一序列回放，先静止 0.6 s、向前 0.50 m/s 共 6.4 s，再停 1 s。 [场景复建和回放命令](stair-terminal-diagnostics.md) · [配置、权重及原始轨迹](https://github.com/Mtrya/go2-stride/releases/tag/stair-hind-clearance-cpu)

```bash
source=/path/to/rough-terrain-balanced-commands/training/policy-0150.pt
archive=/path/to/hind-clearance-experiment
scratch=$(mktemp -d)
for arm in control clearance; do
  uv run --locked --extra genesis go2-genesis-train --device cpu --seed 1 \
    --num-envs 32 --rollout-steps 24 --iterations 40 \
    --config "$archive/$arm.toml" --init-policy "$source" --output "$scratch/$arm"
done
```

## 结果

惩罚组有 113 条环境控制步产生正成本，占全部转移约 0.37%，未乘权成本合计 0.546。两组训练中的台阶机身过线次数按 12、25、45 mm 分层，对照为 7 / 6 / 0，惩罚组为 7 / 4 / 0。

| 权重 | 25 mm 最终机身 X / Y | 25 mm 四足清障与路线 | 45 mm 四足清障与落地 | 30 mm 障碍 | 平地末 0.5 s 速度中位数 |
| --- | --- | --- | --- | --- | --- |
| 起点 | 1.634 / −0.376 m | 未清障，跑满 | 4.86 s 清障，7.88 s 摔倒 | 6.32 s 清障，通过 | 0.295 m/s |
| 对照 20 | 4.555 / −0.614 m | 3.82 s 清障，通过 | 未清障，4.96 s 摔倒 | 未通过 | 0.313 m/s |
| 惩罚 20 | 0.944 / −0.753 m | 未清障，6.34 s 摔倒 | 4.06 s 清障，6.56 s 摔倒 | 未通过 | 0.377 m/s |
| 对照 40 | 0.731 / −1.289 m | 未清障，7.84 s 摔倒 | 3.82 s 清障，6.60 s 摔倒 | 未通过 | 0.351 m/s |
| 惩罚 40 | 0.962 / −0.722 m | 未清障，6.34 s 摔倒 | 未清障，5.06 s 摔倒 | 未通过 | 0.393 m/s |

25 mm 场景中，起点在 3.098 s 首次触末级，触边前 10 ms 球心下降 17.2 mm、触边前一帧球底为 86.9 mm。之后对该级的接触一直持续到回放结束，球心最大 X 为 1.364 m。对照 20 在 3.154 s 首次触边，触边前 10 ms 球心下降 11.4 mm、触边前一帧球底为 100.7 mm，首段连续接触约 0.198 s，在 3.336 s 球后缘完全越过 x = 1.370 m 的前缘。其余三份续训权重的右后足最大 X 均小于 0.89 m，未到这一碰撞位置。这几次回放无法比较同一触边事件后的脱离表现。

四份续训权重均跑满平地序列，但平地前向速度 RMSE 从起点的 0.202 m/s 升至 0.220–0.258 m/s，停步残速也更高。30 mm 障碍中，源权重之外的四份权重均未完整清障。

本轮可以确认开关在正常训练中生效。权重 10 的这次单种子短续训没有支持提高 25 mm 清障、45 mm 落地或平地停步的判断。两组都退化的障碍结果也限制了归因。保留选项用于复查，主训练继续用默认权重 0。若后续重做净空对照，先确认训练与固定回放都能反复到达目标前缘，再决定是否增加训练预算。预留地形未用于本次实验。 [主训练 #26](https://github.com/Mtrya/go2-stride/issues/26)
