# 短时前视遮挡的高台阶基线

[#368](https://github.com/Mtrya/go2-stride/issues/368) 比较训练期连续前视缺失能否提高递推策略的越障稳定性。团队此前发布了一个无状态前视策略的 120 mm 台阶基线，用于判断遮挡时序本身是否会改变清阶和首碰前的动作。[回放代码、六支原始轨迹与汇总](https://github.com/Mtrya/go2-stride/releases/download/go2-perceptive-120mm-stairs/perception-120mm-short-masks.tar.gz)

发布回放先静止 0.6 s，再以 0.34 m/s 指令向前走。四支短遮挡从 0.80 或 1.70 s 开始，分别持续 0.12 和 0.30 s。遮挡期间用机身下方的地面读数填充整个高程扫描。

将每支短遮挡的机身与四足 CSV 和完整前视逐行对齐，核对遮挡前样本一致。从遮挡开始到两支中较早的首次碰撞前，将每只前足的世界坐标减去同帧机身位置，再计算两支相对坐标间的最大绝对差。清阶时间来自发布包的汇总。

| 遮挡起点和时长 | 一致的前缀帧 | 首碰前前足样本 | 前后最大差 | 垂向最大差 | 四足清阶 |
| --- | ---: | ---: | ---: | ---: | --- |
| 0.80 s，0.12 s | 40 | 188 | 39.2 mm | 49.8 mm | 18.52 s |
| 0.80 s，0.30 s | 40 | 178 | 49.9 mm | 54.6 mm | 未清阶 |
| 1.70 s，0.12 s | 85 | 98 | 24.1 mm | 33.6 mm | 未清阶 |
| 1.70 s，0.30 s | 85 | 98 | 34.1 mm | 46.8 mm | 16.02 s |

完整前视于 11.24 s 清阶，持续遮挡未清阶。短时遮挡在同一个固定场景也能改变首碰前动作，且通过结果随遮挡起点和时长变化。递推配对需要保留这些条件的逐项结果。当前四支回放只覆盖一个无状态权重，递推策略的训练收益仍待配对验证。

## 递推配对预检

从 [#361 发布包](https://github.com/Mtrya/go2-stride/releases/tag/go2-recurrent-terrain-occlusion) 取出原始 `encoded-gru-80mm.toml` 与 `train-encoded-gru/policy-0300.pt`。在项目目录用以下命令核对权重哈希、续训兼容性和两份训练配置。预检无需加载 Genesis 或 MuJoCo。

```sh
uv run --locked python tools/run_probe_dropout_pair.py \
  /path/to/encoded-gru-80mm.toml \
  /path/to/train-encoded-gru/policy-0300.pt \
  outputs/probe-dropout-configs --prepare-only
```
