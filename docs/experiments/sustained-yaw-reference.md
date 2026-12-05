# 双向原地转的全程动作参考

[#329](https://github.com/Mtrya/go2-stride/issues/329) 检查从 45 维本体 Actor [第 1,000 次权重](sagittal-ppo-flat-gait.md) 出发，能否恢复双向原地转的后足换步。[#322](bidirectional-yaw-prefix-review.md) 在相同停稳状态上发现，第 500 次权重接管全程可通过双向原地转，接管前 40 ms、200 ms 或 1 s 后切回起点权重都没补回持续换步。

## 配对设置

从 [固定源码](https://github.com/Mtrya/go2-stride/commit/9cf1f5ffdac05b0a66d15547c5dc9394a4d7d3d2) 在同一 Colab L4 先后训练参考组和无参考组。两组共用种子 1、镜像 PPO、每轮 1,024 个环境各 24 步，60 次更新各 1,474,560 个真实仿真步。配方沿用 [#320 无额外惩罚组](pure-yaw-inner-hind-stance.md)。核对有效配置，唯一实验因素是 Actor 参考库。首轮实采指令计数、速度误差、摔倒数、长支撑记录及均值奖励逐项一致。

参考组使用 #322 由第 500 次权重接管整个运动段的两条轨迹，每侧 300 帧原始观测和有界动作，损失权重各 0.25，批量各 64。参考动作仅用于训练。发布的 Actor 自主运行整个 MuJoCo 评估，无接管切换。

## MuJoCo 结果

完整摆动指支撑间连续离地至少 40 ms，计数按左后／右后排列。两条正负转弯的指令均为 ±0.40 rad/s。四个权重全部通过 10 条开发地形和 10 段地形停步。

| 权重 | 左转后足摆动 | 右转后足摆动 | 左／右偏航中位数（rad/s） | 平地路线／停步 |
| --- | --- | --- | --- | --- |
| 无参考 30 | 13／1 | 0／0 | +0.369／−0.367 | 8/10 · 22/22 |
| 全程参考 30 | 3／4 | 6／2 | +0.379／−0.367 | 7/10 · 18/22 |
| 无参考 60 | 0／15 | 12／0 | +0.377／−0.378 | 8/10 · 22/22 |
| 全程参考 60 | 2／27 | 24／0 | +0.337／−0.296 | 8/10 · 22/22 |

参考组第 30 次双向原地转均通过。左转和右转的内侧后足初次完整摆动落地出现在接令后 0.30 s 和 0.62 s，支撑滑速中位数为 9.9 和 6.6 mm/s。两侧转弯的横向速度中位数为 −0.014 和 +0.016 m/s。第 60 次权重仍通过左转，右转的内侧后足回到零次摆动。无参考组两个截点的两侧转弯均未通过。

第 30 次参考权重在纯左移松杆后摔倒，纯右移末停和右移切左移前的停步偏航绝对误差约 0.106 rad/s，超过 0.10 限值。纯左移这条路线的摔倒也使该路线的起步停稳段被整条路线门槛判为失败。第 60 次权重恢复了全部平地停步，纯左移实测中位数为 +0.103 m/s，低于指令 +0.25 m/s。四个截点的各组对角落地差均为 60 ms；第 30 次参考权重的两个对角独占支撑有 93／89 帧，原始 #314 第 1,000 次为 90／89 帧。

这次同设备对照显示全程动作参考在第 30 次能同时恢复双向换步。该能力在 60 次没有同时维持，横移停步也出现了新的回归。后续单独验证近邻权重 [#331](https://github.com/Mtrya/go2-stride/issues/331) 和加入横移松杆动作参考 [#332](https://github.com/Mtrya/go2-stride/issues/332)。

## 复跑

[发布](https://github.com/Mtrya/go2-stride/releases/tag/sustained-yaw-reference-l4)含双臂训练与 MuJoCo 轨迹、检查点、转弯独立重算、原始参考库和复现脚本。解压 `sustained-reproduction.tar.gz`，令 `evidence` 指向解压目录。从固定源码的仓库根目录执行下列命令。起点文件 `policy-1000.pt` 取自 [#314 发布](https://github.com/Mtrya/go2-stride/releases/tag/sagittal-ppo-flat-gait-t4)，SHA-256 为 `51058c91bde57a4d09713c7ea2836a8b8557cf843cd18cd78c549248c2dd6084`。

```sh
uv sync --locked --no-install-project --extra genesis --python 3.13
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
export PYTHONPATH="$PWD/src:$PWD/tools:$evidence/screen"
.venv/bin/python -m go2_stride.genesis.train --device cuda --config "$evidence/control.toml" \
  --init-policy "$evidence/policy-1000.pt" --actor-reference-recipe "$evidence/references/sustained.json" \
  --output sustained
.venv/bin/python -m go2_stride.genesis.train --device cuda --config "$evidence/control.toml" \
  --init-policy "$evidence/policy-1000.pt" --output control-l4
.venv/bin/python "$evidence/screen/screen.py" sustained/policy-0030.pt screen-0030
```

各臂也可直接用发布包中的 `training/policy-0030.pt` 和 `training/policy-0060.pt` 走最后一条评估入口。平地各段从 CSV 独立重算，四份权重的判定逐项一致。
