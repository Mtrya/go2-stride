# 地形课程中的平地环境占比对照

[#199](https://github.com/Mtrya/go2-stride/issues/199) 检验提高复杂地形续训的平地样本比例，能否在一份权重上保留原有四向走停，并提高开发地形通过率。#26 的末权重在开发地形通过 9/10，#169 复算同一权重的平地四向走停从源权重的 6/6 退到 2/6。#42 同时调整过平地比例和指令分布，本轮只改变平地比例。Rudin 等在课程中保留不同难度的样本以减轻遗忘，本轮用固定比例确保每批都有平地样本。 [地形课程](rough-terrain-curriculum.md) · [平地复核](terrain-continuation-flat-retention.md) · [Rudin 等，第 3.1 节](https://proceedings.mlr.press/v164/rudin22a/rudin22a.pdf)

## 配置与复跑

起点为 #152 的 `stop-025/policy-0030.pt`，SHA-256 为 `4e2a4a97db9749599bbdabdbf032ad31b4b99a8f7323c69b969759a31b5c1e41`。两组均用 Ubuntu CPU、锁定的 Genesis 1.5.0 和 MuJoCo 4.1.0、种子 1、48 个环境、24 步展开和 60 次更新，共 69,120 条转移，每 20 次保存权重。比较 `flat_envs_per_group` 取 1 或 3。两组平地环境分别为 12 和 24 个，坡面、台阶、障碍各由 12 个减到 8 个。地形几何、指令范围、Actor 和 PPO 配方使用 #26 的版本。 [起点归档](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-stop-tracking-cpu) · [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47410979504)

同一批权重跑原十条平地路线和 #26 的十个开发地形场景。平地单列六条四向走停和该组的 14 个静止段。十个地形场景使用同一批开发场景，种子 103，按原口径检查机身在界内到达终点且无摔倒。障碍额外核对四个脚端球体均越过末块。使用脚端与机身轨迹复算这些判定。

从起点归档取 `policy-0030.pt`，与本轮归档的 `run.py`、`rough-terrain-scaled-curriculum.toml` 和 `source-sha256.txt` 放在同一目录。两个审计脚本也需放在同一目录。归档保留地形参数、指令序列、轨迹及场景 XML，复跑时由仓库生成机器人网格目录。

```bash
git switch --detach terrain-flat-share-cpu
fixture=/path/to/terrain-flat-share-fixture
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c source-sha256.txt)
uv run --locked --extra genesis python "$fixture/run.py" "$fixture" "$scratch/result"
python /path/to/audit-terrain-flat-share.py "$scratch/result"
```

## 结果

两组各完成 69,120 条转移。25% 组在四类地形各采 17,280 步，50% 组采到 34,560 个平地步和每类 11,520 个非平地步。两组分别采到 1,286 和 2,351 个全零指令步。训练累计摔倒或数值失败分别为 348 和 196 次。下表从 140 条原始回放复算。

| 权重 | 四向走停 | 四向静止段 | 平地十路线 | 开发地形通过 | 地形摔倒 |
| --- | ---: | ---: | ---: | --- | ---: |
| 起点 | 6/6 | 14/14 | 6/10 | 1/10，12 mm 台阶 | 4 |
| 25% 第 20 次 | 1/6 | 11/14 | 1/10 | 2/10，2° 和 4° 坡 | 1 |
| 25% 第 40 次 | 0/6 | 5/14 | 0/10 | 2/10，2° 和 4° 坡 | 6 |
| 25% 第 60 次 | 0/6 | 6/14 | 0/10 | 0/10 | 9 |
| 50% 第 20 次 | 0/6 | 0/14 | 0/10 | 2/10，2° 坡与 12 mm 台阶 | 3 |
| 50% 第 40 次 | 0/6 | 7/14 | 0/10 | 0/10 | 8 |
| 50% 第 60 次 | 0/6 | 0/14 | 0/10 | 0/10 | 8 |

25% 组第 20 次的唯一完整平地路线为左移。50% 组第 20 次的十条平地回放均未摔倒，但四向静止段全部失败。增加平地样本减少了该批训练中的累计摔倒，同时减少了复杂地形经验。没有检查点同时保住四向走停和取得开发地形收益。

## 结论

在单种子、60 次 CPU 更新下，只把平地环境从 25% 增到 50% 未保住平地走停，两组末期开发地形均为 0/10。该短跑的总转移量远小于 #26 的 GPU 训练，其 9/10 结果仍是较长预算下的证据。后续可从 #26 已获得的地形能力出发测试保留，或隔离平地指令本身是否覆盖原来的速度、方向和停步。 [轨迹、权重与审计脚本](https://github.com/Mtrya/go2-stride/releases/tag/terrain-flat-share-cpu) · [主交付验收 #27](https://github.com/Mtrya/go2-stride/issues/27)
