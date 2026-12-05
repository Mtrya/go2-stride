# 横移松杆参考与双向原地转

[#332](https://github.com/Mtrya/go2-stride/issues/332) 检查针对横移松杆的动作参考能否保住 [#329](sustained-yaw-reference.md) 已恢复的双向原地转。#329 第 30 次权重在纯左移松杆后摔倒，右移末停和换向中间停步的偏航绝对误差约 0.106 rad/s，超过 0.10。

## 配对

两次训练都由 [#314 第 1,000 次权重](sagittal-ppo-flat-gait.md) 启动，使用相同的 Colab L4、种子、Genesis 地形课程、镜像 PPO 和左右原地转的完整轨迹参考。两组各比较到第 30 次，采样 737,280 条真实交互。当前运行另保存第 15 次权重。核对有效配置及首次实采的指令计数、速度误差、摔倒数量、支撑与平均奖励，除存档间隔、运行上限及新增的参考库外逐项一致。

新增参考只取原权重自己成功执行的纯左移、纯右移和换向后的左移。每条保留最后 1 s 运动和接下来 1 s 松杆停步，共 300 帧。教师的躯干和四足 CSV 与原发布的筛选逐字节一致。参考库批量 64、权重 0.25。其动作只用于 PPO 训练；部署是同一个 45 输入、512／256／128 隐层的本体 MLP，控制周期 20 ms。

## 开发筛选

| 权重 | 平地路线 | 平地停步 | 双向纯转 | 开发地形／末段停步 |
| --- | ---: | ---: | ---: | ---: |
| #329 双向转参考 30 | 7/10 | 18/22 | 2/2 | 10/10 · 10/10 |
| #332 加松杆参考 15 | 8/10 | 18/22 | 2/2 | 10/10 · 10/10 |
| #332 加松杆参考 30 | 10/10 | 22/22 | 2/2 | 10/10 · 10/10 |

第 30 次权重左移、右移速度中位数为 +0.284、−0.277 m/s，指令为 ±0.25 m/s。松杆后平面速度中位数为 0.010、0.019 m/s，偏航绝对误差 0.017、0.031 rad/s。原地转中位数为 +0.386、−0.374 rad/s，指令为 ±0.40 rad/s。内侧后足各有 3、4 次完整摆动，首次摆动落地在接令后 0.18、0.36 s。45 mm 台阶在 6.60 s 四足清障；55 mm 障碍在 8.52 s 四足清障，随后均在路线内停稳。

+0.50 m/s 前进的实测中位数为 0.532 m/s。两组对角独占支撑为 89／93 帧，组内落地差 60／40 ms，前足之间与后足之间的组内差均为 180 ms，接近 380 ms 周期的一半。[足端视角录像](https://github.com/Mtrya/go2-stride/releases/download/lateral-anchor-main-candidate-l4/anchor-forward.mp4)配合轨迹可见两侧对角交替，也有 83 帧双后足单独支撑。四足支撑期的平面滑速中位数为 30–39 mm/s。所有平地判定经原始 CSV 独立重算，数值最大偏差低于 `1e-12`。

冻结上述第 30 次权重供 [#27](https://github.com/Mtrya/go2-stride/issues/27) 独立验收，SHA-256 为 `f63f2ca92e1a63d5e6b8e81df9fe72f4c2dc44f9515fda23b6a122f870785e32`。本次训练和筛选仅使用开发地形。

## 来源与复现

[候选发布](https://github.com/Mtrya/go2-stride/releases/tag/lateral-anchor-main-candidate-l4)含权重、配置、轨迹、独立重算和参考采集脚本。使用[固定源码](https://github.com/Mtrya/go2-stride/commit/9cf1f5ffdac05b0a66d15547c5dc9394a4d7d3d2)和锁定依赖复跑。将 `lateral-anchor-evidence.tar.gz` 与 `lateral-anchor-reproduction.tar.gz` 解压到同一 `evidence` 目录，并放入 [#314 发布](https://github.com/Mtrya/go2-stride/releases/tag/sagittal-ppo-flat-gait-t4)的 `policy-1000.pt`。直接复跑冻结权重时，可跳到最后一条命令并改用 `"$evidence/training/policy-0030.pt"`。

```sh
uv sync --locked --no-install-project --extra genesis --python 3.13
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
export PYTHONPATH="$PWD/src:$PWD/tools:$evidence/screen"
.venv/bin/python -m go2_stride.genesis.train --device cuda --config "$evidence/anchor.toml" \
  --init-policy "$evidence/policy-1000.pt" --actor-reference-recipe "$evidence/references/anchor.json" \
  --output anchored
.venv/bin/python "$evidence/screen/screen.py" anchored/policy-0030.pt anchor-screen
```
