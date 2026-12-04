# 四向 PPO 的机身高度惩罚

[#133](https://github.com/Mtrya/go2-stride/issues/133) 检验提高已有高度惩罚能否改善零指令站姿，并记录四向起步是否同时出现。原四向 CPU 权重在 Genesis 末期稳定于约 0.104 m 的低姿态，在 MuJoCo 于 0.22 s 达到躯干接触判据。名义关节角对照的机身高度约为 0.24–0.25 m。 [同条件两端回放](scaled-flat-simulator-replay.md)

两次训练从随机初始化开始，共用种子 1、128 个环境、24 步展开、200 次更新和四份检查点。复用原 CPU 对照，处理组把 `environment.base_height` 从 3.0 调到 30.0，目标高度保持 0.25 m。相同低姿态下，单步理论高度扣分从 0.064 增至 0.640。Genesis 官方 Go2 样例也采用机身高度平方误差，其目标和模型与这里不同。 [原 CPU 配方](scaled-flat-ppo.md) · [Genesis Go2 训练示例](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/examples/locomotion/go2_train.py)

用 #126 相同的六条确定性 MuJoCo 回放。四条固定单轴、停步后再起步和停步后换向都从同一站姿开始。独立统计首次 1 s 零指令能否完成、后 0.5 s 机身高度中位数是否达到 0.20 m，以及以前登记的零指令速度和偏航门槛。然后检查实际各运动段和完整摆动。

## 复跑

在包含原四向配方的源码上使用发布包中的 `height-30.toml`，按下列命令开始全新的训练。首次后台作业完成训练后，数值回放和录像共用的子进程时限到期，资产未打包。复跑保留完整数值回放，将末期录像限定为起始 1 s，作业成功。两个实验配置逐项核对，唯一差异为 `environment.base_height`。 [首次作业](https://github.com/Mtrya/go2-stride/actions/runs/47308780638) · [成功复跑](https://github.com/Mtrya/go2-stride/actions/runs/47313880575)

```bash
run=$(mktemp -d)
config=/path/to/scaled-flat-height-reward/height-30.toml
uv run --locked --extra genesis go2-genesis-train --device cpu --config "$config" \
  --num-envs 128 --iterations 200 --output "$run/training"
uv run --locked python - "$run" <<'PY'
import sys
from pathlib import Path
import torch

sys.path.insert(0, "tools")
from run_scaled_flat_ppo import score

torch.set_num_threads(4)
run = Path(sys.argv[1])
for checkpoint in sorted((run / "training").glob("policy-*.pt")):
    score(checkpoint, run / checkpoint.stem, "four", video=False)
PY
```

## 结果

两组各 614,400 条训练转移。对照与提高高度项组分别记录 511 和 479 次训练摔倒或数值终止。高度项组采到前进、后退、左移、右移和停步 177,932、147,048、97,595、133,542 和 58,283 条转移。

| 更新次数 | 起始机身高度中位数，旧／新 | 摔倒回放，旧／新 | 通过回放，旧／新 |
| ---: | ---: | ---: | ---: |
| 50 | 0.224／0.201 m | 3／0 | 0／0 |
| 100 | 0.161／0.183 m | 0／0 | 0／0 |
| 150 | 0.161／0.202 m | 0／0 | 0／0 |
| 200 | 未完成／0.212 m | 6／0 | 0／0 |

每份权重有六条回放，首段指令相同。提高高度项后四份权重都完成首段并达到零指令速度与偏航门槛，其中第 50、150、200 次也达到 0.20 m 的高度门槛。第 200 次的首段后半平移速度中位数为 0.0043 m/s，绝对偏航速率为 0.0077 rad/s。录像显示前腿仍有明显屈曲，1.0 s 时机身倾角约 18.8°。

提高高度项组第 200 次的前、后、左、右实测目标轴速度中位数分别为 +0.00023、−0.00015、−0.00024 和 −0.00002 m/s。四份权重的四向固定回放均没有出现四只脚各自完成两次摆动。这个单种子、128 环境结果支持在更大预算下把低蹲与摔倒作为诊断项，四向能力仍未建立。正式 GPU 保留原配方作为起点，高度项有单独比较的证据。 [权重、完整轨迹与录像](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-height-reward-cpu) · [正式 GPU #126](https://github.com/Mtrya/go2-stride/issues/126)
