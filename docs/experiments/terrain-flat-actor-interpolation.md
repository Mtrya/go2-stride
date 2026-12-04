# 沿同一训练链路筛选平地和开发地形权重

[#205](https://github.com/Mtrya/go2-stride/issues/205) 检查同一训练链路中的 Actor 参数之间是否存在能兼顾平地走停和开发地形的固定策略。#152 取得平地四向 6/6，#26 续训后开发地形为 9/10，#201 再续训得到开发地形 10/10，但平地十路线为 0/10。Wortsman 等在共享初始化的模型中研究参数插值。本轮把插值用作候选筛选，并以闭环回放检验每个候选。 [#201 结果](terrain-candidate-flat-commands.md) · [Wortsman 等](https://proceedings.mlr.press/v162/wortsman22a.html)

## 配置与复跑

以 #201 平衡组第 60 次 Actor 为起点。沿参数直线分别向 #26 的第 600 次 Actor 移动 25%、50%、75%，向 #152 的第 30 次 Actor 移动 15%、35%、60%、80%。三份原权重和七份插值权重都从同一 MuJoCo 4.1.0 环境、同一部署接口评估。仅 Actor 参数参加插值，每个比例保存一份可由正常入口加载的固定权重。输入摘要见归档。 [实际运行](https://github.com/Mtrya/go2-stride/actions/runs/47417404640)

全部权重使用原十条平地轨迹和十个开发地形。开发场景使用种子 103 并共享同一套场景文件。复算原路线判定、运动段、静止段、机身越线和障碍四足清障。预留地形用于另一次独立验收。 [平地判据](scaled-flat-ppo.md) · [地形判据](rough-terrain-curriculum.md)

将 #201 的平衡组 `policy-0060.pt`、#26 的 `training-v2/policy-0600.pt` 和 #152 的 `stop-025/policy-0030.pt` 分别命名为 `balanced-0060.pt`、`terrain.pt` 和 `flat.pt`。将它们与归档的 `run.py` 和校验清单放在同一目录。三个复核脚本也放在同一目录。

```bash
git switch --detach terrain-flat-actor-interpolation-cpu
fixture=/path/to/interpolation-input
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c weights-sha256.txt)
uv run --locked python "$fixture/run.py" "$fixture" "$scratch/result"
python /path/to/audit-terrain-flat-actor-interpolation.py "$scratch/result"
```

## 结果

从 200 条原始 MuJoCo 回放复算判定。表中比例是较早端点在 Actor 参数中的占比。其他参数采用 #201 末权重。

| 权重 | 四向走停 | 平地十路线 | 运动段 | 静止段 | 开发地形 | 55 mm 清障 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| #201 末权重 | 0/6 | 0/10 | 0/12 | 1/22 | 10/10 | 5.28 s |
| #26 原地形 | 2/6 | 2/10 | 3/12 | 22/22 | 9/10 | — |
| 地形 25% | 0/6 | 0/10 | 0/12 | 1/22 | 9/10 | 5.30 s |
| 地形 50% | 0/6 | 0/10 | 0/12 | 11/22 | 10/10 | 7.62 s |
| 地形 75% | 0/6 | 0/10 | 0/12 | 18/22 | 9/10 | — |
| #152 原平地 | 6/6 | 6/10 | 8/12 | 20/22 | 1/10 | — |
| 平地 15% | 0/6 | 0/10 | 0/12 | 19/22 | 9/10 | — |
| 平地 35% | 2/6 | 2/10 | 3/12 | 22/22 | 8/10 | — |
| 平地 60% | 0/6 | 0/10 | 3/12 | 0/22 | 4/10 | — |
| 平地 80% | 0/6 | 0/10 | 4/12 | 0/22 | 3/10 | — |

地形 50% 权重保住全部十项开发地形，静止段比 #201 末权重多通过 10 段。改善集中在同一重置状态的十次起步前静止。该权重运动后有 11/12 个停步段的平移速度超限，偏航均在限内。前进运动的实测速率中位数为 0.680 m/s，高于 0.50 m/s 指令和 0.15 m/s 的误差门槛。平地 35% 权重通过前进和再起步，保住 22/22 个静止段，开发地形丢失 45 mm 台阶和 55 mm 障碍。

## 结论

本轮七个比例均未同时达到两套门槛。地形 50% 权重可作为后续停步训练起点，已经保住开发地形和起步前静止。运动后残余平移、前进超调、后退和横移仍需验证。插值结果只适用于本轮固定比例和同一训练链路。 [权重、轨迹与审计脚本](https://github.com/Mtrya/go2-stride/releases/tag/terrain-flat-actor-interpolation-cpu)
