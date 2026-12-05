# 从相同停稳姿态学习左移接令

[#309](https://github.com/Mtrya/go2-stride/issues/309) 检验左移首段参考能否通过匹配候选停稳姿态而改善换脚。两组从 #299 仅接令第 100 次权重开始，唯一差异是接令后前 2 s 的 100 帧。对照组使用 #152 自身停步后的左移轨迹，配对组使用 #306 从 #299 的停步姿态出发的轨迹。实际重放核对配对参考到接令首帧为止的本体观测与起点策略逐项相同。旧参考首帧的关节位置 RMS 差为 0.312 rad。后续左移、左右纯转、停步与 55 mm 障碍样本一致。 [#306 参考轨迹](left-stride-entry-reference.md)

Colab T4 两组各完成 100 次 PPO 更新和 2,457,600 条 Genesis 转移。首轮输入采样和奖励一致，冒烟权重分别完成 500 步数值有限的 MuJoCo 回放。每组 6 个参考分组，每个小批各抽 64 帧。左右纯转、55 mm 障碍和左移入场各用 0.25 权重，后续左移和停步各用 0.125。使用 [#303 已验证的固定参考训练入口](flat-swing-reference-training.md)。对十条平地路线和十个开发地形的逐段结果由机身和足端轨迹复算。

| 权重 | 平地路线 | 平地停步 | 左移左前足摆动 | 左／右纯转 | 开发地形 | 55 mm 四足清障 |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 起始 100 | 6/10 | 22/22 | 0 | 是／是 | 10/10 | 7.64 s |
| 原参考 50 | 5/10 | 22/22 | 0 | 否／否 | 10/10 | 8.12 s |
| 原参考 100 | 5/10 | 22/22 | 0 | 否／否 | 9/10 | 7.92 s |
| 配对参考 50 | 6/10 | 22/22 | 0 | 否／是 | 10/10 | 7.28 s |
| 配对参考 100 | 5/10 | 22/22 | 0 | 否／否 | 10/10 | 7.80 s |

四份续训权重在固定左移中的左前足均全程接触。配对 50 保住困难地形及右转，新增后退组合，左移和左转换脚仍未通过。配对 100 恢复右移，但失去了起点的双向转向摆动。保留 #299 作为当前开发权重。

从同一 #299 停稳姿态开始左移时，首帧参考动作 RMS 差在起点、原参考 100、配对参考 100 上分别为 0.701、0.676、0.580。配对 100 在固定参考 0.5–2 s 的动作 RMS 差已降至 0.042；实际自主回放在同一时段的本体观测 RMS 差仍为 0.497，左前足零次完整摆动。这次在相同姿态下检验了接令第一帧，确定该动作误差仍高；在后续相同参考状态上学到的动作仍未稳定出现在自主回放中。 [训练、逐帧轨迹与同姿态复算](https://github.com/Mtrya/go2-stride/releases/tag/left-stand-paired-ppo-t4)

归档中包含可复跑配方及全部参考数组。在 [执行代码版本](https://github.com/Mtrya/go2-stride/commit/7f0daac1c65838acda7ed291c023590b980b3832) 将 `archive` 指向训练归档的解包目录，将 `initial` 指向 #299 发布的 `policy-entry-0100.pt`。

```bash
run=$(mktemp -d)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl
for arm in self-stand candidate-stand; do
  uv run --locked --extra genesis go2-genesis-train --device cuda \
    --config "$archive/recipe.toml" --init-policy "$initial" \
    --actor-reference-recipe "$archive/references/$arm.json" --output "$run/$arm"
done
PYTHONPATH="$PWD/tools" uv run --locked python "$archive/screen.py" "$run/screens" \
  "$initial" "$run/self-stand/policy-0050.pt" "$run/self-stand/policy-0100.pt" \
  "$run/candidate-stand/policy-0050.pt" "$run/candidate-stand/policy-0100.pt"
```
