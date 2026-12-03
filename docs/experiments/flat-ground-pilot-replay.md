# 平地试验权重的独立复核

## 问题与判据

[Issue #15](https://github.com/Mtrya/go2-stride/issues/15) 独立复核 [#4 的平地试验](https://github.com/Mtrya/go2-stride/issues/4)。从团队共享的三组权重重跑默认 10 s 序列，分别比较发布时与当前评估器的逐步实测速度、各轴 RMSE 和首跌。再把录像和逐步足端接触对齐，判断 0.50 rad 权重在右转组合段如何移动。

逐步接触以两对对角足（左前与右后、右前与左后）交替支撑为判据，沿用 DeFazio 等人在步态判读中明确统计接触组合的做法。对连续两帧均接触的足取世界坐标系内的水平球心位移，再除以 20 ms 求速度。这个统计排除了从摆动切入接触的跨帧位移，便于复核支撑期内足端是否贴地移动。 [DeFazio 等，图 3 和图 7](https://arxiv.org/html/2107.10969v3)

## 运行配置

- 权重来自 [flat-ground-pilot](https://github.com/Mtrya/go2-stride/releases/tag/flat-ground-pilot)。外包 SHA-256 是 `7868c07e41f38dfa8628e7bc0d7eb37a7f44341dfd82a69a3a17119b076ac74c`。另外下载两段录像并核对了 Release 的 SHA-256。
- 原评估器对应 Release 标签 `f7a1c4d6be584604724d82f6c68813625b5616f4`。用于导出足端的评估器来自 `05426b0ccf5385c84563a9b9b44b379db3993e79`。两者均加载仓库固定的 Menagerie 平地模型，控制周期 20 ms，物理步长 2 ms。
- [Ubuntu CI 复跑](https://github.com/Mtrya/go2-stride/actions/runs/47081467560) 按锁文件安装 Python 3.13.18、MuJoCo 4.1.0 和 PyTorch 2.15.0+cu132，推理在 CPU 上运行。复跑从固定站姿开始，使用确定性动作。Windows 的应用程序控制阻止了本机动态库载入，本轮 MuJoCo 结果来自 Ubuntu 作业。
- 三组原始速度、逐步足端轨迹与评估摘要可通过 [独立复核数据附件](https://github.com/Mtrya/go2-stride/releases/tag/flat-ground-pilot-replay) 获取，ZIP 的 SHA-256 是 `03b21de07b42d7faa4662377c48de2b535bbe60af0e216b3722e778c5839cc5b`。

在 Linux 上从 `05426b0` 工作副本运行下列命令。`released-*.csv` 来自标签中的原评估器，`replay-*.csv` 来自导出足端轨迹的评估器。

```bash
scratch=$(mktemp -d)
gh release download flat-ground-pilot --repo Mtrya/go2-stride \
  --pattern flat-ground-pilot.tar.gz --dir "$scratch"
printf '%s  %s\n' \
  7868c07e41f38dfa8628e7bc0d7eb37a7f44341dfd82a69a3a17119b076ac74c \
  "$scratch/flat-ground-pilot.tar.gz" | sha256sum -c -
tar -xzf "$scratch/flat-ground-pilot.tar.gz" -C "$scratch"

git fetch origin tag flat-ground-pilot
test "$(git rev-parse 'flat-ground-pilot^{commit}')" = \
  f7a1c4d6be584604724d82f6c68813625b5616f4
mkdir "$scratch/release-src"
git archive flat-ground-pilot src | tar -x -C "$scratch/release-src"
uv sync --locked
export OMP_NUM_THREADS=1

for checkpoint in baseline/policy-0300.pt progress/policy-0200.pt wider/policy-0200.pt; do
  run=${checkpoint%/*}
  weight="$scratch/flat-ground-pilot/$checkpoint"
  PYTHONPATH="$scratch/release-src/src" uv run --locked python -m go2_stride.eval_mujoco \
    "$weight" --metrics-out "$scratch/released-$run.json" \
    --trajectory-out "$scratch/released-$run.csv"
  uv run --locked go2-mujoco-eval "$weight" --metrics-out "$scratch/replay-$run.json" \
    --trajectory-out "$scratch/replay-$run.csv" \
    --foot-trajectory-out "$scratch/replay-$run-feet.csv"
done
```

## 结果

两份评估器都从三个权重各跑出 500 步、10 s 有限轨迹，均未摔倒。沿时间和命令逐点对齐后，两次重跑的三轴实测速度都与发布 CSV 完全相同，最大绝对差为 0。

| 权重 | 前向 RMSE (m/s) | 横向 RMSE (m/s) | 转向 RMSE (rad/s) |
| --- | ---: | ---: | ---: |
| 初版，300 次更新 | 0.581522 | 0.156418 | 0.264403 |
| 方向奖励，200 次更新 | 0.571468 | 0.163340 | 0.296648 |
| 动作幅度 0.50 rad，200 次更新 | 0.603908 | 0.125255 | 0.200631 |

下表取各运动段后半程的实测中位数，按（前向 m/s、横向 m/s、转向 rad/s）排列。

| 权重 | 0.6 m/s 直行 | 1.0 m/s 直行 | 左转组合 (0.5, 0.25, 0.4) | 右转组合 (0.4, −0.25, −0.4) |
| --- | --- | --- | --- | --- |
| 初版 | (0.0181, 0.0035, −0.0264) | (0.0033, 0.0022, −0.0122) | (−0.0014, 0.0001, −0.0052) | (0.0001, −0.0009, 0.0046) |
| 方向奖励 | (0.0000, −0.0002, −0.0010) | (0.0161, −0.0025, −0.0204) | (−0.0069, −0.0003, 0.0015) | (0.0148, −0.0027, 0.0066) |
| 0.50 rad | (0.0002, 0.0001, −0.0026) | (0.0001, −0.0001, −0.0039) | (0.0007, −0.0012, 0.0146) | (−0.0681, −0.1643, −0.5869) |

三组在两个直行段的 200 个控制采样点都保持四足接触。发布录像的 1–5 s 片段可看到四脚基本停在原处。0.50 rad 权重在 7–9 s 右转片段的机身偏航明显，前足反复抬落。该段的 100 个采样点均未出现仅一对对角足接触，细分如下。 [初版录像](https://github.com/Mtrya/go2-stride/releases/download/flat-ground-pilot/baseline-0300.mp4) · [0.50 rad 录像](https://github.com/Mtrya/go2-stride/releases/download/flat-ground-pilot/wider-actions-0200.mp4)

| 足 | 接触占比 | 由无接触到接触次数 | 连续接触帧的水平球心速度中位数 (m/s) |
| --- | ---: | ---: | ---: |
| 左前 | 92% | 7 | 0.1488 |
| 右前 | 67% | 13 | 0.3311 |
| 左后 | 100% | 0 | 0.1027 |
| 右后 | 100% | 0 | 0.2280 |

## 结论

这三组共享权重可以由另一位成员按发布版本重放。0.50 rad 权重改善了默认序列上的横向和转向误差，变化集中在右转组合段。该段前向实测方向与指令相反，两只后足保持接触且球心有明显水平位移。结合接触顺序与录像，这组权重仍缺少持续对角步态。以上结论覆盖 Release 中的旧权重和默认平地序列。对下一轮直行或混合策略，停步段和两对对角足的接触顺序仍应和各轴跟踪一起核对。 [平地训练主任务 #4](https://github.com/Mtrya/go2-stride/issues/4)
