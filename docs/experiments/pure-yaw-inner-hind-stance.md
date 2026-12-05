# 原地转内侧后足的长支撑惩罚

[#320](https://github.com/Mtrya/go2-stride/issues/320) 检查是否能用一项定向训练代价，让 [#314 第 1,000 次权重](sagittal-ppo-flat-gait.md) 在原地转时换后足，同时保留四类开发地形、停步和前进时序。该权重能跟踪双向偏航，但左转的左后足与右转的右后足各零次完整摆动。

## 配对设置

两组均从同一份 #314 Actor 开始，恢复 Actor 观测归一化和动作标准差，Critic 和优化器按训练入口重新初始化。沿用同一采样种子、左右镜像、1024 环境及 24 步 rollout，在 Colab T4 各更新 60 次，保存第 30、60 次权重。两组原本都对纯转所有脚的长支撑扣分。实验组在同一纯转触发范围内，对内侧后足额外使用系数 0.6 的既有超时支撑量，左转对应左后足、右转对应右后足。每组采样 1,474,560 条真实交互。已有纯转触发用例通过，两组各三次 CUDA 冒烟的首次实采指令、速度误差、摔倒及纯转支撑统计一致，权重均完成 500 步 MuJoCo 有限性回放。

## 结果

四份权重均为平地 8/10、平地停步 22/22、开发地形和地形停步各 10/10。唯一失败的是双向原地转。完整摆动指接触之间连续离地至少 40 ms，摆动首时刻以接令为零。表中的后足计数始终按左后／右后排列。

| 权重 | 左转后足摆动 | 右转后足摆动 | 左／右转内侧后足首次落地（s） | 偏航中位数（rad/s） |
| --- | --- | --- | --- | --- |
| #314 起点 | 0／2 | 2／0 | —／— | +0.365／−0.358 |
| 对照 30 | 0／1 | 0／0 | —／— | +0.373／−0.365 |
| 对照 60 | 23／1 | 1／13 | 0.34／0.30 | +0.375／−0.376 |
| 额外惩罚 30 | 0／1 | 1／0 | —／— | +0.350／−0.357 |
| 额外惩罚 60 | 0／0 | 0／0 | —／— | +0.374／−0.370 |

第 60 次对照重新获得了内侧后足换步，两个方向都由外侧后足的 1 次摆动卡在门槛下。额外惩罚两份权重的两个内侧后足仍缺少完整摆动，第 60 次双侧的两个后足均一直缺少完整摆动。额外惩罚 60 的内侧后足支撑滑速中位数约为 0.015／0.014 m/s，整个运动段的接触记录支持固定支点的表现。两组前进的两组对角落足差仍在 40–60 ms，开发越障和速度跟踪得以保留。这次配对支持保留原配方作为起点。一次从相同停稳状态短暂接管的回放，可以进一步区分起步换脚和持续换脚。 [诊断 #322](https://github.com/Mtrya/go2-stride/issues/322)

## 复跑

[发布](https://github.com/Mtrya/go2-stride/releases/tag/pure-yaw-inner-hind-t4) 含双臂配置、执行脚本、权重、固定路线轨迹和独立足端重算。从 [运行源码](https://github.com/Mtrya/go2-stride/commit/63142f46bf27d238da1d5c8312c2558f3cfe9513) 用锁定依赖复跑。起点取 [#314 的 `policy-1000.pt`](https://github.com/Mtrya/go2-stride/releases/tag/sagittal-ppo-flat-gait-t4)，SHA-256 为 `51058c91bde57a4d09713c7ea2836a8b8557cf843cd18cd78c549248c2dd6084`。

```bash
uv run --locked --extra genesis python -m go2_stride.genesis.train \
  --device cuda --config /path/to/inner-hind.toml \
  --init-policy /path/to/policy-1000.pt --output /tmp/yaw-inner-hind-rerun
python /path/to/audit_turns.py /path/to/screens/control-0060 /path/to/screens/inner-hind-0060
```
