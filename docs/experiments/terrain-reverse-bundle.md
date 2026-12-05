# 可从 MuJoCo 常规入口加载的后退叠加候选

[#237](https://github.com/Mtrya/go2-stride/issues/237) 将 #235 的回标学生叠加策略封装成一个可分享的 `.pt`。包内包含冻结地形 Actor、后退 Actor 及其原始控制参数。连续权重公式和观测仍沿用 #235。MuJoCo 固定评估和实时遥控经同一个加载入口读取，现有普通检查点继续可用。 [原型记录](terrain-reverse-action-blend.md)

## 输入与复跑

从 #221 取 `weights/blend-50.pt`，从 #231 取 `student-state/policy-0500.pt`。前者 SHA-256 为 `4f39d23f6623d0320534d8b25d4922759574e59b0a6a74246a0df398fb5e0412`，后者为 `7b12c87a471d511b3bdc0a388d254ae54aba779e9d5e5c5be78e13de1e54f592`。 [#221 权重](https://github.com/Mtrya/go2-stride/releases/tag/terrain-stop-checkpoint-blend-cpu) · [#231 权重](https://github.com/Mtrya/go2-stride/releases/tag/terrain-backward-state-coverage-cpu)

```bash
uv run --locked python -m go2_stride.mujoco.policy terrain.pt reverse.pt reverse-blend.pt
uv run --locked python tools/eval_terrain_candidate.py reverse-blend.pt /tmp/terrain --videos obstacles-55mm
uv run --locked go2-mujoco-eval reverse-blend.pt --schedule backward-schedule.json --trajectory-out backward.csv
uv run --locked go2-mujoco-teleop reverse-blend.pt
```

固定评估使用 Ubuntu CPU、MuJoCo 4.1.0、20 ms 控制周期。开发地形使用种子 103，后退复用 #235 三个固定工况。从正常评估入口输出逐帧机身和足端 CSV，对照 #235 回标学生叠加组。另录制站姿后退和 55 mm 障碍的固定回放。实时入口的自动测试用真实物理控制器执行一步三轴指令，窗口和实时输入由测试环境替代。 [打包验证作业](https://github.com/Mtrya/go2-stride/actions/runs/47449985813)

## 结果

首次带录像地形评估超过 260 s。分开数值回放与录像后，十个开发地形和三种后退均跑完，第一次独立录像超过 240 s。最终录像改为独立进程以 480×270、10 帧/s 输出，两个片段均已生成。最终验证提交 `e41cb5ea62b7964c55986025c7f464d81f24beb0`，91 项测试通过、15 项跳过。 [首次作业](https://github.com/Mtrya/go2-stride/actions/runs/47447132902) · [第二次作业](https://github.com/Mtrya/go2-stride/actions/runs/47448590896)

13 条回放的机身与足端 CSV 和 #235 回标学生叠加组逐项一致。十个开发地形全部通过，55 mm 障碍在 7.56 s 四足清障。三条后退均通过运动门槛，其中两条通过随后停步。−0.30 m/s 后退的首秒平移速率中位数为 0.104 m/s，超过 0.08 m/s 门槛。录像抽帧可见机身低伏、前足摆动不对称，站姿后退时左前足仅有两次完整摆动。固定轨迹和录像供开发复核，现场遥控和预留地形由主验收另行验证。 [#235 轨迹](https://github.com/Mtrya/go2-stride/releases/tag/terrain-reverse-action-blend-cpu)

单文件 `reverse-blend.pt` 的 SHA-256 为 `ebc721e854b79f802e8e600a206a3e9e6f579c194b04087e846cf4a52593d6de`。原始归档的 SHA-256 为 `af2435afabb64a3aa620e5d5ecf64b1a4e0e774cdf6a997c6abec47d8d2872df`。将审计脚本解包到同一目录，运行 `python audit-terrain-reverse-bundle.py /path/to/terrain-reverse-bundle /path/to/terrain-reverse-action-blend` 复核权重和轨迹。 [候选、原始轨迹与录像](https://github.com/Mtrya/go2-stride/releases/tag/terrain-reverse-bundle-cpu)
