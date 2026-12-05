# 横移与后退组合参考动作的 PPO 对照

[#303](https://github.com/Mtrya/go2-stride/issues/303) 比较对相同本体观测使用两种动作目标，能否补足回放中的单足拖脚。两组均从 [#299 仅接令第 100 次权重](https://github.com/Mtrya/go2-stride/releases/tag/left-turn-reference-windows-t4) 出发。在 [#300](flat-swing-references.md) 左移、右移与后退组合的三组成功轨迹中，每组取 300 帧运动观测。对照组用冻结起点在这些观测上的有界均值动作，参考组用原轨迹的动作。两组共用起点成功的左右原地转、55 mm 障碍和静止参考。每个小批每组抽 64 帧，三组待改善运动和静止的均方误差权重各为 0.125，左右纯转和障碍各为 0.25。

两组在 Colab T4 以同一种子、1,024 个环境和 24 步展开各运行 100 次更新，共 2,457,600 条转移。首轮 Genesis 指令计数、奖励和摔倒数一致。两份 3 次更新权重从普通 MuJoCo 入口各完成 500 步。两组的参考观测及权重逐帧核对，差异仅为三个待改善运动组的目标动作。十条平地路线和十条开发地形的判定由机身和足端轨迹独立复算。 [训练提交](https://github.com/Mtrya/go2-stride/commit/52a985668e2124518aab62285e8456ade33f259f)

| 权重 | 平地路线 | 平地停步 | 左移／右移／后退组合 | 左／右纯转 | 开发地形 | 55 mm 四足清障 |
| --- | ---: | ---: | --- | --- | ---: | --- |
| 起始 100 | 6/10 | 22/22 | 否／否／否 | 是／是 | 10/10 | 7.64 s |
| 对照 50 | 6/10 | 22/22 | 否／是／否 | 否／是 | 9/10 | 未清障 |
| 对照 100 | 5/10 | 22/22 | 否／是／否 | 否／否 | 10/10 | 8.16 s |
| 参考 50 | 4/10 | 21/22 | 否／否／是 | 否／否 | 7/10 | 8.10 s |
| 参考 100 | 6/10 | 22/22 | 否／是／否 | 否／是 | 10/10 | 8.72 s |

参考 100 在固定轨迹上的动作 RMS 差分别为 0.102（左移）、0.120（右移）、0.059（后退组合），低于对照 100 的 0.648、0.645、0.134。实际闭环中，四份续训权重的左移左前足均零次完整摆动。参考 100 的该足接地占 99.7%，支撑滑速中位数 0.048 m/s。对照两份和参考 100 均恢复右移，后者右后足有九次完整摆动、中位时长 40 ms、支撑滑速中位数 0.018 m/s，偏航后半段中位数 +0.035 rad/s。参考 50 的后退组合左前／右后各有 4／5 次完整摆动，参考 100 的这两足都未完成摆动。所有续训权重都保住 45 mm 台阶，没有一份同时保住起始权重的两向转向和十个开发场景。

在独立诊断中，以候选自行运行、由原参考完成 1 s 站停、或由原参考在站停后继续运动 0.5／2 s 作为四种起点，再切回同一个普通 Actor。24 条回放全部跑满且无摔倒，切换后单独复算速度和四足摆动。仅参考 100 在先用原参考完成 2 s 左移后通过接下来的 4 s 左移，逐足完整摆动为 2／11／20／16，末段停步通过。只换站停和前 0.5 s 都未恢复该足换脚。后退组合的全部切换仍未通过。混合执行用于定位运动状态，发布权重均为单一普通 Actor。

保留 #299 仅接令第 100 次权重作为开发起点。参考 100 已能从部分左移状态继续换脚，仍缺从静止进入这些状态的能力。后退组合在本轮接管状态中也未形成稳定摆动，需要分别诊断。预留地形与手柄验收仍由 #27 负责。 [权重、训练配置、轨迹和审计](https://github.com/Mtrya/go2-stride/releases/tag/flat-swing-reference-training-t4)

从训练发布解包 `archive`，从起始发布取 `policy-entry-0100.pt`。根据上面的训练提交检出版本。使用归档的七组参考数据和同一配置复跑。

```bash
archive=/path/to/comparison
initial=/path/to/policy-entry-0100.pt
run=$(mktemp -d)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl
for arm in control reference; do
  uv run --locked --extra genesis go2-genesis-train --device cuda \
    --config "$archive/recipe.toml" --init-policy "$initial" \
    --actor-reference-recipe "$archive/references/$arm.json" --output "$run/$arm"
done
PYTHONPATH="$PWD/tools" uv run --locked python "$archive/screen.py" "$run/screens" \
  "$initial" "$run/control/policy-0050.pt" "$run/control/policy-0100.pt" \
  "$run/reference/policy-0050.pt" "$run/reference/policy-0100.pt"
```

接管回放使用同一发布的 `replay-prefix.py`。将 `previous` 指向 #299 对照归档的解包目录，把 #152 的 `policy-0030.pt` 放在该目录并命名为 `lateral-reference-policy-0030.pt`。在同一 MuJoCo 环境运行 `PYTHONPATH="$PWD/tools" uv run --locked python /path/to/replay-prefix.py "$archive" "$previous" /path/to/new-prefix-output`。
