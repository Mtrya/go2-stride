# 新地形起点的后退和左移示范筛选

[#223](https://github.com/Mtrya/go2-stride/issues/223) 原定从 #221 的 50% 配比权重训练后退和左移，先用同一物理状态复核 #219 筛出的教师片段。状态会受先前动作影响，因此只将实际速度和逐足摆动均达标的目标片段用于训练。 [起点](terrain-stop-checkpoint-blend.md) · [接管方法](terrain-movement-handoff.md) · [Ross 等](https://proceedings.mlr.press/v15/ross11a.html)

## 配置与复跑

锁定 MuJoCo 4.1.0，在 Ubuntu CPU 以 20 ms 控制周期运行。起点是 #221 的 `weights/blend-50.pt`，教师为 #182 第 300 次和 #152 第 30 次权重。保留同一仿真和上一动作，教师只负责目标运动段。每只足须完成两次摆动，速度仍按原分段门槛。低幅左移只做开发回放。出于联合训练的样本要求，任一方向无合格样本时结束该作业。 [实际作业](https://github.com/Mtrya/go2-stride/actions/runs/47434647812)

从归档获取 `run.py`、`evaluate.py` 和 `weights-sha256.txt`。将 #221 的 `blend-50.pt` 命名为 `source.pt`，#152 和 #182 的对应权重命名为 `flat-four.pt` 和 `flat-three.pt`。在仓库根目录运行。

```bash
git switch --detach 6604d439713d97cc64fade2e03ada251e4c8c2ad
fixture=/path/to/fixture
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c weights-sha256.txt)
uv run --locked python "$fixture/run.py" "$fixture" "$scratch/result"
python /path/to/audit-terrain-motion-distill.py "$scratch/result"
```

审计脚本和 `audit-lateral-mirror.py` 放在同一目录。原始归档 SHA-256 为 `dc7feff9e3752022acec7880781cc3d0c717bf1ce70bed7194eb4410928dd794`。 [原始回放与脚本](https://github.com/Mtrya/go2-stride/releases/tag/terrain-motion-distill-cpu)

## 结果

作业 88 项通过、15 项跳过。起点复现 10/10 开发地形及两条完整平地路线。重新计算五条示范的速度、足端摆动和后续停步。

| 目标段 | 目标轴中位数 (m/s) | 最少完整摆动 | 目标段达标 | 交回后停步 |
| --- | ---: | --- | --- | --- |
| 后退 −0.50 | −0.479 | 左前 2 | 是 | 是 |
| 后退 −0.30 | −0.397 | 右前、左后、右后各 24 | 是 | 否 |
| 前进后后退 −0.50 | −0.479 | 左前 3 | 是 | 否 |
| 左移 +0.25 | +0.280 | 左后 1 | 否 | 是 |
| 前进后左移 +0.25 | +0.319 | 右前 1 | 否 | 是 |

两条左移的各轴误差均达标，摆动次数不足。原策略的正常后退仍接近静止，左移只有约 0.011 m/s。联合训练没有启动，归档没有新策略权重。

## 结论

三条后退片段可用作新起点的非零指令示范，后续停步需要独立验证。左移需在不同转入状态下重查有无四足完整摆动的示范。当前证据不能判断联合训练能否保住地形。
