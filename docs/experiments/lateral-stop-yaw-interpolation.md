# 原地转参考续训权重与横移停步的插值

[#331](https://github.com/Mtrya/go2-stride/issues/331) 检查两份原生 Actor 的近邻插值能否同时保住双向原地转与横移停步。两端是 [#314 第 1,000 次权重](sagittal-ppo-flat-gait.md) 与 [#329 第 30 次原地转参考续训权重](https://github.com/Mtrya/go2-stride/releases/tag/sustained-yaw-reference-l4)。前者通过 8/10 平地和 22/22 停步，两侧原地转失败；后者通过双向原地转，纯左移在松杆后摔倒，右移停步与换向中间停步的偏航超线。

沿用 [#324](same-run-sagittal-interpolation.md) 的归一化坐标转换。把原权重 Actor 第一层折算到参考权重的观测均值和方差，然后在同一坐标内插值 Actor 参数。使用 #322 发布的左右转 600 帧原始观测验证折算前后的动作，最大绝对差为 `4.40e-7`。MuJoCo 每次加载单一固定 Actor。两个发布端点的散列写在脚本中。

| 参考权重占比 | 平地 | 停步 | 双向原地转 | 对角独占支撑帧，FL+RR／FR+RL |
| --- | ---: | ---: | ---: | ---: |
| 25% | 8/10 | 22/22 | 0/2 | 89／94 |
| 50% | 6/10 | 18/22 | 0/2 | 91／93 |
| 75% | 6/10 | 20/22 | 0/2 | 95／90 |

25% 恢复了两侧横移及相关停步。后两个比例都未通过右移与换向；50% 的换向回放有一次摔倒。三者均未通过两侧原地转，因此本次没有触发开发地形回归。原始平地轨迹独立重算与公布的判定一致。能同时达到开发筛选的候选来自另一项横移松杆参考对照 [#332](https://github.com/Mtrya/go2-stride/issues/332)。

[结果包和审计](https://github.com/Mtrya/go2-stride/releases/tag/lateral-stop-yaw-interpolation-cpu)包含三个插值权重、轨迹和 `blend_turn_reference.py`。从发布指定的源码以锁定依赖运行，令 `weights` 指向存放 `policy-1000.pt` 和 `sustained/training/policy-0030.pt` 的目录。除结果包外还需要 [#329 的复现包](https://github.com/Mtrya/go2-stride/releases/download/sustained-yaw-reference-l4/sustained-reproduction.tar.gz)中的 `references/` 和 `screen/`。

```sh
export PYTHONPATH="$PWD/src:$PWD/tools:$reproduction/screen"
.venv/bin/python "$archive/blend_turn_reference.py" "$weights" "$reproduction/references" blends
```
