# 从地形候选续训对照平地三轴指令

[#201](https://github.com/Mtrya/go2-stride/issues/201) 检查能否恢复平地走停，同时保住地形候选已能通过的路线。#26 候选通过 9/10 个开发地形，#169 复核其四向走停为 2/6。#199 从原平地策略接入课程，增加平地环境比例没有阻止退化。本轮从地形候选出发，固定平地环境比例，比较两种平地指令分布。Youm 等在续训时控制 Actor 更新幅度以保留已有运动，两组据此共用较低的 Actor 学习率。 [地形候选](rough-terrain-curriculum.md) · [平地复核](terrain-continuation-flat-retention.md) · [比例对照](terrain-flat-share.md) · [Youm 等，III-C.5](https://arxiv.org/html/2311.02304#S3.SS3.SSS5)

## 配置与复跑

起点为 #26 的 `training-v2/policy-0600.pt`，SHA-256 为 `e54532e91674cc9c54f4750a72f7711e2d1b1a7028fb14976d856a39e4512cbc`。两组共用 Ubuntu CPU、锁定的 Genesis 1.5.0 和 MuJoCo 4.1.0、种子 1、48 个环境、24 步展开、60 次更新，各 69,120 条转移，每 20 次保存权重。平地、坡面、台阶、障碍各有 24、8、8、8 个环境。基础学习率上限与初值均为 5 × 10⁻⁵，Actor 倍率 0.25。 [起点发布](https://github.com/Mtrya/go2-stride/releases/tag/terrain-curriculum-scaled-continuation) · [后台作业](https://github.com/Mtrya/go2-stride/actions/runs/47414048829)

两组使用同一课程、奖励和非平地 0.5 m/s 前进命令。对照沿用 #26 平地分布，在三分之一抽样时下发 0.5 m/s 固定正向指令。平衡组采用对称三轴配方，前后速度区间为 ±0.50 m/s，横移 ±0.25 m/s，偏航 ±0.60 rad/s。前后和横移的非零最小值分别为 0.25、0.12 m/s。纵向、横向、偏航、静止和组合的类别权重为 21、21、16、8、34，固定正向抽样占比为零。

每份权重测试原平地十路线和种子 103 的十个开发地形，四向走停和新增三轴路线单列。地形通过要求保持在路线内到达终点、无摔倒，障碍场景还需四足清障。保留判定要求续训权重通过起点通过的每一个地形场景。 [平地判定](scaled-flat-ppo.md) · [地形判定](rough-terrain-curriculum.md)

从 #26 发布包取起点权重，与实验归档中的 `run.py`、两份 TOML 和 `source-sha256.txt` 放在同一目录。三个审计脚本放在同一目录。

```bash
git switch --detach terrain-candidate-flat-commands-cpu
fixture=/path/to/terrain-candidate-flat-commands-input
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c source-sha256.txt)
uv run --locked --extra genesis python "$fixture/run.py" "$fixture" "$scratch/result"
python /path/to/audit-terrain-candidate-flat-commands.py "$scratch/result"
```

## 结果

两组均完成 69,120 条转移，复算全部 140 条 MuJoCo 回放。对照与平衡组的训练摔倒或数值失败分别为 0 和 2 次。平衡组的后退抽样由 800 增至 2,240 步，横移由 2,700 增至 9,420 步，偏航由 2,280 增至 6,907 步，零指令由 1,480 增至 2,540 步。两组仍分别有 48,480 和 38,100 步单轴前进，均包含非平地固定前进。

| 权重 | 四向走停 | 平地十路线 | 运动段 | 静止段 | 开发地形 | 原九项保留 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 起点 | 2/6 | 2/10 | 3/12 | 22/22 | 9/10 | 9/9 |
| 对照 20 | 0/6 | 0/10 | 0/12 | 12/22 | 7/10 | 7/9 |
| 对照 40 | 0/6 | 0/10 | 0/12 | 16/22 | 6/10 | 6/9 |
| 对照 60 | 0/6 | 0/10 | 0/12 | 6/22 | 5/10 | 5/9 |
| 平衡 20 | 0/6 | 0/10 | 0/12 | 11/22 | 9/10 | 9/9 |
| 平衡 40 | 0/6 | 0/10 | 0/12 | 1/22 | 10/10 | 9/9 |
| 平衡 60 | 0/6 | 0/10 | 0/12 | 1/22 | 10/10 | 9/9 |

原 55 mm 障碍中，起点停在 x=1.153 m，第 40、60 次平衡权重分别在 5.80 和 5.28 s 四足清障。两次均无摔倒，在路线终点的横向偏移分别为 −0.173 和 −0.140 m，四块障碍均有机身投影穿过其纵横范围的采样。两次之后继续向左侧漂出，终点之后的偏移未计入该路线通过条件。

平衡第 60 次纯右转的偏航中位数为 −0.313 rad/s，接近 −0.4 rad/s 指令，但同时向前 0.177 m/s，右后足仅完成一次摆动。纯后退的前向速度中位数仍接近零，纯前进为 0.710 m/s，超过 0.50 m/s 指令的原误差门槛。平地结果同时受跟踪和步态条件限制。

## 结论

这次单种子配对得到两份通过全部开发场景的权重。平衡组在开发地形优于同期对照，平地完整路线、运动段和停步却都有退化。优先保留第 40、60 次作开发地形候选，复核 55 mm 越障和退化的平地行为。目前未得到满足两套门槛的统一权重。 [六份权重和回放](https://github.com/Mtrya/go2-stride/releases/tag/terrain-candidate-flat-commands-cpu) · [主交付验收 #27](https://github.com/Mtrya/go2-stride/issues/27)
