# 越障姿态惩罚与足端绊碰

[#407](https://github.com/Mtrya/go2-stride/issues/407) 比较放宽越障姿态惩罚并加入足端绊碰惩罚，能否提高高障碍和真崎岖地形的通过率。原 [#405](https://github.com/Mtrya/go2-stride/pull/405) 已加入台阶和离散障碍的姿态门控。这里允许将门控扩展到连续崎岖和碎块，并将绊碰项限定在相同地形，便于保持平地训练奖励一致。

[Extreme Parkour 的实现](https://github.com/chengxuxin/extreme-parkour/blob/main/legged_gym/legged_gym/envs/base/legged_robot.py) 使用水平足端力超过竖直分量绝对值四倍的判据。该事件表示侧向重接触。判断它是否改善越障需要同时看实际通过、摔倒和首碰前的动作。

## 对照配置

两组使用同一个 [地形指令对照权重](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-terrain-commands)。从 `perception-terrain-command-results.tar.gz` 取出 `perception-terrain-command-control/policy-0100.pt` 和 `full-speed-perceptive-terrain-command-control.toml`。权重的 SHA-256 为 `852a387c94ce5d8094fe238e6a59f0a5874caebc894269b337437d8163987e94`。两组都从历史配方移除当前训练器不支持的 `obstacle_start_hold_s`、`terrain_command_mix` 和 `posture_command_sampling`。

复制整理后的配置作为处理组，再把下列设置加到其已有的 `[environment]` 中。两组的模型、布局、命令、种子和训练预算相同。对照组沿用默认值。

```toml
climb_upright_scale = 0.25
climb_base_height_scale = 0.5
climb_vertical_velocity_scale = 0.5
climb_relax_rough = true
climb_min_forward_m_s = 0.40
feet_stumble = 0.1
feet_stumble_climb_only = true
```

处理组仅在越障地形、指令前向速度超过 0.40 m/s 且高度目标处于标称站姿的 25 mm 范围内启用这两项改动。0.40 m/s 是固定平地回放的慢走指令。这样，平地与坡面、零速、慢走及低位指令段保留原有奖励。0.34 m/s 档障碍与台阶训练行继续沿用原奖励。

先检查两组续训兼容性，再用处理组进行小规模冒烟。正式配对用种子 1 和 2，每支 128 个环境、24 步展开、150 次更新。以下命令以对照组种子 1 为例。

```sh
uv run --locked python tools/check_init_policy.py control.toml policy-0100.pt
uv run --locked --extra genesis go2-genesis-train --device cuda \
  --config control.toml --init-policy policy-0100.pt --seed 1 \
  --num-envs 128 --iterations 150 --output outputs/control-1
uv run --locked python tools/eval_acceptance.py outputs/control-1/policy-0150.pt \
  outputs/control-1-development --split dev --case stand --case height \
  --case walk-and-trot --case running-stop --case obstacles --case rough --case rubble
```

开发回放补充 0.115 和 0.125 m 两档离散障碍。用 `go2-mujoco-terrain obstacles` 生成 `rough-development` 的同种子场景，通过 `--parameters` 传入含 `obstacle_height_m` 的 JSON 文件。将每个场景生成在相应输出目录的 `scenes/obstacles`，再由 `tools.eval_acceptance.evaluate_case` 使用同一个开发集障碍用例回放。原 0.130 m 参数场景仍使用上面的验收入口。所有场景都保存轨迹、足端轨迹、首碰和录像，并记录 XML 中最高碰撞块的实际高度。固定开发用例使用 [#372](https://github.com/Mtrya/go2-stride/issues/372) 的验收判据。

分开报告完整路线、四足清障、摔倒及平地各用例结果。有首碰的回放在首碰前 0.30 s 内比较前足球底净空及机身俯仰角。采样到的俯仰角位于固定验收输出的 `body.csv`，首碰与场景信息位于 `summary.json`；无首碰的回放单独报告。若处理组只靠摔前冲过末端提高到达计数，或者平地零指令、蹲起和跑停出现退化，就保留现有奖励配方。两项改动一起打开，配对结果衡量组合改动的效果。

## 当前结果

张量测试覆盖地形分组和绊碰力阈值。固定物理状态下调用训练环境的 `step`，平地、坡面、停步、慢走和低位指令的奖励与对照逐值一致。符合门控条件的样本，实测奖励差等于放宽的高度惩罚减去绊碰项。两组配置均已用记录中的权重核对，七项处理参数均由训练环境读取。仍需提交配对训练后的固定回放、原始轨迹和录像。
