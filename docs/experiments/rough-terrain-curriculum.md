# Genesis 复杂地形课程训练

[Issue #8](https://github.com/Mtrya/go2-stride/issues/8) 验证从已发布平地策略继续训练后，Go2 能否在坡面、台阶和障碍地面上完成路线并跟踪指令。第一轮核对训练课程的几何和升降级，比较平地初始化权重与课程检查点在开发地形的表现。课程成熟后再固定权重与评估条件，使用预留地形进行验收。

## 课程设置

平地保留三轴混合指令。坡面、台阶和障碍各占约四分之一的并行环境，起步时给出 0.5 m/s 持续前向指令。每个环境从最低难度开始，在边界内走到终点就升一级，摔倒、越出路线侧边界或 12 s 内未到达终点则降一级。场景几何与 MuJoCo 生成器共用。课程只使用开发尺寸以内的坡度、高度和独立训练种子。

| 地形 | 第一级 | 第二级 | 第三级 |
| --- | ---: | ---: | ---: |
| 坡面 | 2° | 4° | 8° |
| 台阶级高 | 12 mm | 25 mm | 45 mm |
| 障碍高度上限 | 12 mm | 30 mm | 55 mm |

Actor 使用原有 45 维本体和指令输入。Critic 额外读取机身线速度和沿机身偏航方向布置的 12 个采样点在地面上的相对高度。训练段基于正下方表面计算机身离地高度，平地保留原有的对角支撑奖励。初始化沿用平地 Actor 和动作分布，新增高度输入后的 Critic 独立初始化。难度按实际通过路线来调整，借鉴 Rudin 等人的地形课程。本轮只训练沿路线前进的跨越能力，平地负责保留变向和停步指令。 [Rudin 等，第 3.1 节](https://proceedings.mlr.press/v164/rudin22a.html)

## 本地验证

从 [平地 Release](https://github.com/Mtrya/go2-stride/releases/tag/flat-ground-walking) 解压 `flat-ground-walking.tar.gz`，保留 `retain-forward/policy-0200.pt` 的相对路径。CPU 冒烟使用四类地形各一个环境，采样 8 步并执行一次 PPO 更新。测试使用九组训练课程的 108 个点比对 Critic 高度查询与 MuJoCo 向下射线，高度差在 2 µm 公差以内。另在 Genesis 中验证到达终点时重置到更高一级、偏出路线后降级。

```bash
uv run --locked --extra genesis go2-genesis-train --device cpu --num-envs 4 --rollout-steps 8 --iterations 1 --config configs/rough-terrain-curriculum.toml --init-policy retain-forward/policy-0200.pt --output /tmp/go2-rough-smoke
uv run --locked --extra genesis pytest -q tests/test_genesis_terrain.py
```
