# Genesis 平地训练与 MuJoCo 迁移

## 问题与判据

[Issue #4](https://github.com/Mtrya/go2-stride/issues/4) 验证同一份 Go2 策略权重能否从 Genesis 训练直接迁移到 MuJoCo，在默认 10 秒序列中跟踪前后、横向及转向速度。比较零动作站立对照与训练策略的逐轴 RMSE、首跌时间和指令稳定后半段的实测速度中位数。用跟随录像观察直行时的对角节律，以及变速和转向时的拖脚、滑移和机身抖动。

## 运行配置

用两边共用的 Menagerie `unitree_go2/go2.xml`，控制周期 20 ms，物理步长 2 ms。训练载入同一份 MJCF 碰撞几何，按关节名设置共享 PD 增益和 MuJoCo 编译出的力矩限制。Genesis 使用 MuJoCo 兼容模式及椭圆摩擦锥，训练时在各环境对四个小腿链接的摩擦系数同时乘以 0.75 到 1.25 的随机因子。记录文件 `config.json` 包含两边读回的模型参数、控制配置和实际软件版本。公开例程中的速度跟踪奖励和 Rudin 等人的足端腾空奖励提供了初版配置的参考。 [Genesis Go2 示例](https://genesis-world.readthedocs.io/en/v1.4.5/user_guide/policy_training/examples/locomotion.html) · [Rudin 等](https://proceedings.mlr.press/v164/rudin22a.html)

| 核对项 | 两边的结果 |
| --- | --- |
| 总质量 | 15.206408 kg |
| 关节阻尼、库仑摩擦、反射惯量 | 2 N·m·s/rad、0.2 N·m、0.01 kg·m²，对每个驱动关节相同 |
| PD 与力矩限制 | 40 N·m/rad、1 N·m·s/rad。髋外展和大腿为 ±23.7 N·m，小腿为 ±45.43 N·m |
| 站立关节角 | 每条腿 0、0.9、−1.8 rad，按 FL、FR、RL、RR 映射 |
| 足端碰撞球 | 四只脚各一个半径 0.022 m 的球，相对小腿链接偏移 (−0.002, 0, −0.213) m |

CPU 冒烟运行使用 Genesis World 1.5.0、PyTorch 2.15.0+cpu、MuJoCo 4.1.0 和种子 1。训练 2 个环境，每个采 8 步，执行一次 PPO 更新。以下命令从源码复跑同一流程。

```bash
uv sync --locked --extra genesis
uv run --locked --extra genesis go2-genesis-train --device cpu --num-envs 2 --rollout-steps 8 --iterations 1 --seed 1 --output /tmp/go2-flat-smoke
MUJOCO_GL=egl uv run --locked go2-mujoco-eval /tmp/go2-flat-smoke/policy-0001.pt --metrics-out /tmp/go2-flat-smoke/mujoco.json --trajectory-out /tmp/go2-flat-smoke/mujoco.csv --video-out /tmp/go2-flat-smoke/mujoco.mp4
```

## 结果与当前判断

| 权重 | 存活时间 | 前向 RMSE (m/s) | 横向 RMSE (m/s) | 转向 RMSE (rad/s) | 平面路程 (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 零动作站立 | 10.0 s | 0.596 | 0.158 | 0.253 | 0.043 |
| CPU 冒烟权重 | 10.0 s | 0.596 | 0.158 | 0.253 | 0.036 |

CPU 冒烟跑通了采样、更新、权重保存和 MuJoCo 加载。两份权重在指令变化时都基本原地站立。平地速度跟踪、步态质量和下一阶段的验收范围需要首轮 GPU 训练的结果。
