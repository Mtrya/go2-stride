# 12 mm 台阶接触前的本体观测对照

## 问题与判据

[Issue #24](https://github.com/Mtrya/go2-stride/issues/24) 用 [#8 的 CPU 试训权重](https://github.com/Mtrya/go2-stride/releases/tag/rough-terrain-cpu-pilot) 为 [#10 的前视比较](https://github.com/Mtrya/go2-stride/issues/10) 建立本体观测阴性对照。用同一权重、初始站姿和指令在平地与 12 mm 开发台阶运行。按 2 ms 物理步记录首个机器人与台阶的接触，再比较严格早于该时刻的四足球心坐标。

HIM 从本体观测中的运动响应推断外部状态。这决定了比较窗口应在物理首触之前结束。当前权重使用仓库的纯本体 Actor。测量逐足的世界坐标差和第一处大于 10⁻¹² m 的坐标差。 [HIM](https://arxiv.org/abs/2312.11460)

## 运行配置

使用 Release 中的 `training/policy-0100.pt`，其 SHA-256 为 `75bf7d9f38680dfe3a8ebe2c6a9a7f4542f0d0dc300e73fbb18caa3664ef3a88`。测试用 `stairs-0` 的地形参数和种子 `8589934598`，两次均从相同站姿和物理状态重置。指令为 0.6 s 零指令、6.4 s 前向 0.5 m/s、1.0 s 零指令。20 ms 控制周期中含 10 个物理步。

[Ubuntu CI](https://github.com/Mtrya/go2-stride/actions/runs/47089440632) 在 `8f55507aae14764f51f3620b17ae36c96e5b8051` 的代码基础上复跑，使用 Python 3.13.18、MuJoCo 4.1.0 和 PyTorch 2.15.0+cu132 的 CPU 推理。成对轨迹和两次评估摘要已归档。 [数据附件](https://github.com/Mtrya/go2-stride/releases/tag/pre-contact-negative-control)

从已安装锁定依赖的仓库运行下列命令。

```bash
run_dir=$(mktemp -d)
gh release download rough-terrain-cpu-pilot --repo Mtrya/go2-stride \
  --pattern rough-terrain-cpu-pilot.tar.gz --dir "$run_dir"
tar -xzf "$run_dir/rough-terrain-cpu-pilot.tar.gz" -C "$run_dir"
pilot="$run_dir/rough-terrain-cpu-pilot"
weight="$pilot/training/policy-0100.pt"
printf '%s  %s\n' \
  75bf7d9f38680dfe3a8ebe2c6a9a7f4542f0d0dc300e73fbb18caa3664ef3a88 "$weight" |
  sha256sum -c -
uv run --locked python -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["parameters"]))' \
  "$pilot/mujoco/scenes/stairs-0/terrain.json" > "$run_dir/parameters.json"
cat > "$run_dir/schedule.json" <<'JSON'
[
  {"duration_s": 0.6, "vx_m_s": 0, "vy_m_s": 0, "wz_rad_s": 0},
  {"duration_s": 6.4, "vx_m_s": 0.5, "vy_m_s": 0, "wz_rad_s": 0},
  {"duration_s": 1.0, "vx_m_s": 0, "vy_m_s": 0, "wz_rad_s": 0}
]
JSON
export OMP_NUM_THREADS=1

for kind in stairs flat; do
  uv run --locked go2-mujoco-terrain "$kind" "$run_dir/$kind" \
    --seed 8589934598 --parameters "$run_dir/parameters.json"
  uv run --locked go2-mujoco-eval "$weight" --terrain-dir "$run_dir/$kind" \
    --schedule "$run_dir/schedule.json" --track-obstacle-contact \
    --metrics-out "$run_dir/$kind.json" --trajectory-out "$run_dir/$kind-speed.csv" \
    --foot-trajectory-out "$run_dir/$kind-feet.csv"
done
uv run --locked python tools/compare_pre_contact.py \
  --obstacle-metrics "$run_dir/stairs.json" --obstacle-trajectory "$run_dir/stairs-speed.csv" \
  --obstacle-feet "$run_dir/stairs-feet.csv" --control-trajectory "$run_dir/flat-speed.csv" \
  --control-feet "$run_dir/flat-feet.csv" --output "$run_dir/pre-contact.csv"
```

## 结果

两次均完成 400 个控制步，摔倒数为 0。台阶回放重现了发布的前向 RMSE 0.243909 m/s，平地为 0.189133 m/s。

| 事件 | 时间或结果 |
| --- | --- |
| 最后一个接触前采样 | 1.040 s |
| 首次物理接触 | 1.056 s，左前足 `FL` 与 `stride_step_0` |
| 接触前成对采样 | 52 个控制点，四足共 208 对，三个坐标的最大绝对差均为 0 |
| 第一处大于 10⁻¹² m 的坐标差 | 1.060 s，左前足的台阶减平地差为 (0.082, 0.163, 0.322) mm |

录像中约 0.9–1.4 s 可见机器人接近台阶，前足落在台阶边缘附近。随后机身和四足逐步越过阶面。首触的毫秒时间来自物理接触记录。 [代表录像](https://github.com/Mtrya/go2-stride/releases/download/rough-terrain-cpu-pilot/12-mm-stairs.mp4)

## 结论

这组本体权重在首触前给出完全一致的足端轨迹，首处分歧出现在碰障后的第一个控制采样点。前视策略复跑时可复用同一对比方法，将碰障后的被动变化与接触前的足端调整分开判断。这组数据适用于已发布 CPU 权重和这对开发场景。
