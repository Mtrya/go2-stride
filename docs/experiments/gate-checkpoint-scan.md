# #519 全地形门控中间检查点筛选

[#527](https://github.com/Mtrya/go2-stride/issues/527) 检验 [#523](https://github.com/Mtrya/go2-stride/issues/523) 的结论是否遗漏了一个“台阶路线完成且不摔倒”的中间权重。若存在，它比继续改门控范围更接近当前主交付缺口。

## 问题与判据

在冻结开发集上扫描 [#519](https://github.com/Mtrya/go2-stride/issues/519) 全地形 crossing 进度门控臂的 0100、0200、0300、0400 检查点：

1. `stairs` 是否路线完成、无摔倒、四足清障；
2. `ramp`、`rough`、`low-friction` 的地形停步是否保持；
3. 站立、停步、速度/方向组是否退化；
4. 开发集总通过数作综合判据，台阶判据优先。

## 运行配置

- 代码：`fc6fc97f417dbcd753071f2672a459c6e4e0f043`，Windows，Python 3.13.14、MuJoCo 4.1.0、Torch 2.15.0+cpu；`uv sync --locked`。
- 权重：[Release go2-519-progress-gate](https://github.com/Mtrya/go2-stride/releases/tag/go2-519-progress-gate) 的 `v2c-gate.tar.gz`。四个检查点 SHA-256：
  - 0100 `4967d9dfb2cd0d5fa76ea9120b70d247372bcc0d0aa2921d5a3c9b7894231c4b`
  - 0200 `9f8d7b39aae8519143ec10f20b65409402cbba3d9485950ec0b558e708de90df`
  - 0300 `9b99c14dbb195b0552bddcfed82a0d8f6014201a38c7419e6bdafca7831ec956`
  - 0400 `753dc423f277c7d0319a2740646505433030694ecbae66352e584e50d08d9f76`
- 命令：

```sh
uv run --locked python tools/eval_acceptance.py <checkpoint> <output> --split dev --no-video
```

0400 同时与发布 `gate-dev-summary.json` 对照。全部四个检查点都在本次独立环境复跑，避免只比较不同平台的汇总。

## 结果

| 检查点 | 开发集 | `stairs` | 台阶生存 / 步数 | 基座终点 X | 路线 / 清障 | `ramp` | `rough` | `low-friction` |
| --- | ---: | --- | --- | ---: | --- | --- | --- | --- |
| 0100 | 10/17 | 摔倒 | 1.42 s / 71 | 0.614 m | 否 / 否 | 失败 | **通过** | 失败 |
| 0200 | 8/17 | 摔倒 | 2.22 s / 111 | 0.805 m | 否 / 否 | 失败 | 失败 | 失败 |
| 0300 | 8/17 | 摔倒 | 1.92 s / 96 | 0.826 m | 否 / 否 | 失败 | 失败 | 失败 |
| 0400 | 9/17 | 末段摔倒 | 9.68 s / 484 | 3.771 m | **是 / 是**（6.24 s 清障） | 失败 | **通过** | 失败 |

- 0100 的总通过数最高（10/17），但 1.42 s 就在首级台阶前摔倒；0200/0300 把终点推到约 0.8 m 后仍在第二级附近摔倒。
- 0400 是唯一跑完整条路线并满足四足清障的检查点，但在 9.68 s 从末段平台边缘摔下；侧视关键帧可见机身俯冲、足端离地。发布汇总记录同一模式（终点 X≈3.856 m，约 9.76 s 摔倒），本次独立运行终点略短，仍是同一失败类型。
- 四个检查点的 `ramp`、`rough`、`low-friction` 都至少有一项 `terrain-stop` 退化；0400 还保留了 `rough` 通过，但扰动与总通过数仍低于阶段 C 的 12/17。

关键帧：[0100 首级摔倒](assets/gate-checkpoint-scan/stairs-0100-frame.png) · [0400 末段摔倒](assets/gate-checkpoint-scan/stairs-0400-frame.png)。

## 结论

全地形门控臂不存在“路线完成且不摔倒”的中间检查点。进度门控在训练早期带来的是更早摔倒，在 0400 才突破路线，但摔倒从首级前转移到了末段平台边缘；它解决了停车套利，却没有解决末段落地和地形停步。该负结果排除了仅靠检查点选择交付 120 mm 稳定通行的方案。

下一步应把训练信号直接放在末段落地/停步上：让最后一级之后的四足稳定接触成为奖励或课程门槛，同时保留普通地形停步指标；不应继续在同一门控权重附近做更细的检查点扫描。后续执行项见 [#528](https://github.com/Mtrya/go2-stride/issues/528)。

## 产物

- [四个检查点独立 summary](assets/gate-checkpoint-scan/)
- [发布 0400 summary](assets/gate-checkpoint-scan/published-0400-summary.json)
- [台阶侧视关键帧](assets/gate-checkpoint-scan/)
