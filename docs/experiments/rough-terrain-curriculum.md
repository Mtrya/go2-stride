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

## CPU 试训

使用 [8663bce](https://github.com/Mtrya/go2-stride/commit/8663bcee44ac6504946302c0770e7921e505bed9)、Genesis 1.5.0、PyTorch 2.15.0 和种子 1，运行 32 个环境、100 次更新，每次采样 24 步，共 76,800 条转移。训练结束时，8 个坡面环境均在第三级。第二级台阶和障碍各仅通过一次，说明两个课程确实进入了更高难度，但成功仍少。

```bash
uv run --locked --extra genesis go2-genesis-train --device cpu --seed 1 --num-envs 32 --rollout-steps 24 --iterations 100 --config configs/rough-terrain-curriculum.toml --init-policy retain-forward/policy-0200.pt --output /tmp/go2-rough-pilot
```

MuJoCo 比较同一套课程几何中的平地初始权重和第 100 次检查点。回放依次给 0.6 s 零指令、6.4 s 前向 0.5 m/s 和 1 s 零指令。下表给出机身达到的最远前向位置。终点分别为坡面 2.05 m、台阶 1.81 m、障碍 2.25 m。

| 课程地形 | 平地初始化 | CPU 第 100 次检查点 |
| --- | --- | --- |
| 2° 坡面 | 3.13 m，通过 | 4.33 m，通过 |
| 4° 坡面 | 2.91 m，通过 | 3.77 m，通过后摔倒 |
| 8° 坡面 | 2.23 m，通过 | 2.65 m，通过后摔倒 |
| 12 mm 台阶 | 1.21 m，未通过 | 3.36 m，通过 |
| 25 mm 台阶 | 0.95 m，未通过 | 1.61 m，摔倒 |
| 12 mm 障碍 | 3.32 m，通过 | 1.37 m，未通过 |
| 30 mm 障碍 | 0.63 m，未通过 | 1.51 m，未通过 |

12 mm 台阶是本轮可复跑的改善。第 100 次检查点在 5.00 s 走到终点，横向偏移 0.309 m，全程无摔倒。逐步足端轨迹显示两只前足约在 4.3 s 先踏上末段平台，右后足在 4.84 s 随后触地。在 25 mm 台阶上，机身于 6.62 s 越出侧边界，在 6.98 s 摔倒，说明路线内的横向稳定性也是此例的瓶颈。四类开发地形的默认常规序列仍未显示完整的越障跟踪能力。原 12.5 s 平地跟踪序列的前向 RMSE 从 0.149 升至 0.198 m/s，停步段前向速度中位数从 −0.004 升至 0.136 m/s。下一轮 GPU 训练同时关注更高课程的到达率和停步漂移，保留停步检查点对照。

[CPU 检查点、训练日志、开发地形回放与台阶录像](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-cpu-pilot)

下载并解压试训归档，在仓库根目录运行以下命令可复放 12 mm 台阶。我用发布归档重放时，400 条速度记录和 1,600 条足端记录与发布 CSV 完全一致。

```bash
run=/path/to/rough-terrain-cpu-pilot
info="$run/mujoco/scenes/stairs-0/terrain.json"
scratch=$(mktemp -d)
jq .parameters "$info" > "$scratch/course.json"
uv run --locked go2-mujoco-terrain stairs "$scratch/stairs" --seed "$(jq -r .seed "$info")" --parameters "$scratch/course.json"
MUJOCO_GL=egl uv run --locked go2-mujoco-eval "$run/training/policy-0100.pt" --terrain-dir "$scratch/stairs" --schedule "$run/mujoco/cross.json" --trajectory-out "$scratch/velocity.csv" --foot-trajectory-out "$scratch/feet.csv" --video-out "$scratch/stairs.mp4"
```
