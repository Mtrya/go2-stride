# 增大初始动作标准差，能否兼得对角小跑和矮阶上行？

**在第 1000 次，两组都以前后足成对交替。** 将初始动作标准差从 0.30 提到 0.50，0.90 m/s 段的纵向速度误差略降，70 mm 上行从 6/6 降到 5/6。按 [#671 的预定判据](https://github.com/Mtrya/go2-stride/issues/671)，不接续这份打底权重，不动预留集和默认演示。

[0.30 录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-foundation-030.mp4) · [0.50 录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-foundation-050.mp4) · [0.50 权重](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-foundation-050.pt) · [复现包](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-foundation-exploration.tar.gz)

## 追上速度时，哪两只脚在支撑？

MuJoCo 原始开发场景 `sprint-stop` 先走 2 s，再给 0.90 m/s 持续 2 s。按[现有验收](../../tools/eval_acceptance.py)检查后 1 s 的 50 帧。每组独占对角支撑至少 8%，两组相差至多 25 个百分点，还要通过同段其他分项。上行沿用[打底实验](staged-hardening.md)的 0.45、1.00、1.20 m/s，各立即起步或等 0.60 s，要求 70 mm 全部登顶。两项均满足才进入下一段。

| 初始标准差 | 纵向 RMSE（m/s） | 左前右后 / 右前左后 | 双前 / 双后 | 腾空 | 70 mm | 120 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0.182 | 0 / 0 | 18 / 19 | 13 | 6/6 | 0/6 |
| 0.50 | 0.145 | 0 / 0 | 20 / 21 | 8 | 5/6 | 0/6 |

表中支撑列只计恰好两足着地的帧数。0.50 还剩一帧其他支撑。两组小跑段均只有 `diagonal_trot` 未过。录像中两前足几乎同时触地，随后换成两后足。0.30 在后续变速时提前结束，录像共 517 帧，0.50 共 600 帧。两段都完整覆盖小跑窗口。[Go2 步态研究图示](https://arxiv.org/pdf/2403.10723#page=6)在固定速度下切换步态，对照逐足接触。这里只借用同速看足序的方法，策略没有步态指令。

![两组打底在前后足之间切换。直接训练第 800 次四足全程接触，第 1200 次同色对角足开始交替](assets/foundation-exploration.png)

每列 20 ms，有色表示接触，同色表示同一对角。前两行是本次对照，后两行是追加的 [#655 直接训练](perceptive-clean-hardening.md)回放。

- 两组打底的第 200 次尚未追上指令。第 400、600、800、1000 次均有双前和双后独占，未出现独占对角支撑。
- #655 初始标准差也是 0.50。第 800 次四足持续接触，纵速 RMSE 为 0.901 m/s。第 1200 次两组独占对角支撑为 24% 和 30%，纵速 RMSE 为 0.073 m/s，从该点到第 3200 次每隔 400 次都通过小跑分项。缺少第 1000 次快照，无法确定转换时点。后四个原定候选的逐步速度、机身、足迹与 #655 一致。
- #655 同时改变了指令范围、地形、动力学与观测扰动，不能据此断定放宽指令就能促成对角小跑。[#669](staged-hardening.md)先在窄范围学成前后同步，再切全速，直到 3200 仍未恢复对角交替。下一轮优先保留直接训练的全速起点，检验取消固定最高档上行能否改善登顶，同时复查小跑。

## 上行和一挡起步

0.50 的 70 mm 失败发生在 1.00 m/s 立即起步。左前足 0.652 s 触阶，1.28 s 跌倒，机身到 x = 1.14 m，未到 1.81 m 终点。同速多等 0.60 s 即登顶。Genesis 训练中的 70 mm 上行累计成功 / 失败从 1360 / 528 变为 2715 / 665，冻结到 MuJoCo 却少过一条。训练包含采样和课程升降，两组经历的回合数也不同，不能从累计成功数推断确定性通过率。

按 [#648](https://github.com/Mtrya/go2-stride/issues/648) 给一挡 0.35 m/s 持续 4 s，末两秒以 20 ms 记录四足离地至少 60 ms 后再落地的总次数。前足滑移按 2 ms 物理步积分法向力大于 10 N 时的接触点切向速率。

| 标准差 | 前一指令（m/s） | 实速（m/s） | 完整摆动 | 左前 / 右前滑移（mm） |
| --- | ---: | ---: | ---: | ---: |
| 0.30 | 0 | 0.561 | 26 | 277 / 274 |
| 0.30 | 1.00 | 0.561 | 28 | 278 / 275 |
| 0.50 | 0 | 0.0003 | 0 | 1.6 / 1.6 |
| 0.50 | 1.00 | 0.416 | 0 | 336 / 330 |

0.30 两种起步下四足都有完整摆动，但超过目标速度。0.50 从静止几乎不动，从三挡降速仍能前进，期间四足同时接触占 70%。小滑移要结合有没有起步一起看。

## 训练与复跑

两组复用[同一源码](https://github.com/Mtrya/go2-stride/commit/7fd8f391921077d5a2b3106fc74ee929c1b8387f)和[打底配置](../../configs/perceptive-staged-foundation.toml)。0.30 直接取自 #669。0.50 从随机参数开始，Colab T4、Genesis 1.5.0、PyTorch 2.15.0+cu132。先以 416 环境做 32 次资格检查，用时 51.1 s。正式 seed 1、1,024 环境 × 24 步 × 1,000 次，共 24,576,000 条转移，训练循环 2,619.8 s。两轮导出的配置各自与 #669 同规模配置仅 `policy.initial_std` 不同。动作缩放 0.85 rad，限幅前的初始标准差从 0.255 变为 0.425 rad。单种子结果不能估计跨种子成功率。

[复现包](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-foundation-exploration.tar.gz) SHA-256 为 `6db739b339479586314b70597842a4e1f9fc95223d8e017d0c37a233ba3a1de3`。两组权重、日志和逐份摘要在 `0.30`、`0.50`，#655 的八个检查点在 `direct`。核对 `pairs.csv`、`height-pairs/*/trials.csv`、`entry/response.csv` 和 `entry/slip.csv` 可重算上表。录像按 50 Hz 从实际控制回放重渲染，每步与原轨迹核对。

Linux CPU 按 [#669 的软件环境](staged-hardening.md#训练和复跑)准备 Mesa EGL、FFmpeg、ffprobe 和 DejaVu Sans。下载后在空目录执行以下命令。

```sh
set -eu
tar -xzf go2-foundation-exploration.tar.gz
mkdir source
tar -xzf foundation-exploration/eval-source.tar.gz -C source
cd source
uv sync --locked
uv pip install pillow==13.0.0
bash ../foundation-exploration/scripts/reproduce.sh ../foundation-exploration ../replay
```

从归档源码复跑，179 份 CSV、45 张 PNG 和 2 段 MP4 逐字节一致，152 份 JSON 解析结果和 8 份 NPZ 中的 48 个数组相同。另在 Colab 重训 0.50 时，将解压后的 `foundation-exploration/colab` 复制到新的 GPU 实例，在该目录依次运行 `bash run.sh qualify` 和 `bash run.sh formal`。重训 0.30 使用 [#669 的第一段](staged-hardening.md#训练和复跑)。
