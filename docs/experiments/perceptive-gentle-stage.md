# 前视温和课程的开发回放

[#446](https://github.com/Mtrya/go2-stride/issues/446) 的两阶段方案先在温和课程训练 160 点 CNN，再续训联合配方。第一阶段可以用 [#351 的固定探索规程](encoded-probe-training-80mm.md) 检查 80 mm 台阶与离散障碍。两场景分别使用种子 8589934603 和 8589934607，从默认站姿起跑，等待 0.60 s，按 0.50 m/s 直行 6.40 s，最后停步 1.00 s。

```sh
uv run --locked python tools/eval_perceptive_gentle_stage.py "$weight" "$out"
uv run --locked python tools/eval_perceptive_gentle_stage.py \
  "$weight" "$out-masked" --flat-forward-height
```

整条路线执行完毕、未摔倒、在侧界内到达终点且四足在首次出界前越过末块远缘，才算通过。输出包括检查点哈希、场景几何和种子、首次足端碰撞及出界时刻、路线和清障判定、逐步速度及足端轨迹。两条路线用于复核一阶段探索能力。续训后的正式验证仍使用 [#372](https://github.com/Mtrya/go2-stride/issues/372) 的完整开发集，预留集留到最终候选冻结后。

## 用已发布权重复核入口

在 MuJoCo 4.1.0 WASM CPU 复跑六条路线，每条执行完整 400 步。用 [#351 的历史前视权重](https://github.com/Mtrya/go2-stride/releases/tag/encoded-forward-probe-80mm-t4) 复现了四条回放的首次碰撞、清障和通过判定。真实前视支在 7.02 s 四足清完台阶；遮蔽后未清阶。离散障碍两支均未清障。场景与机器人 XML 的内容相同；跨运行环境的接触后最大前进位置有差异，真实前视障碍支为 2.52 m，原发布为 1.64 m。两次都未到路线终点。

[#409 联合配方的第 300 次权重](https://github.com/Mtrya/go2-stride/releases/tag/go2-409-joint-training-v1) 在两个 80 mm 场景均未触及首块，最远机身位置分别为 9.8 mm 和 8.6 mm。这是已发布的原联合配方参照。第一阶段的新权重尚待发布。

## 第一阶段权重的开发台阶分级

用 [Weiyi 的种子 1 权重](https://github.com/Mtrya/go2-stride/releases/tag/go2-446-stage1-gentle) 在固定的 `rough-development` 台阶几何上比较 12、25、45 和 80 mm，每次只改变每级台阶的高度。沿用上述台阶种子与八秒指令。12 和 25 mm 另跑同权重遮蔽支。全部六条 MuJoCo 4.1.0 WASM CPU 回放均执行 400 步，无摔倒或出界。

| 台阶高度 | 真实扫描最远机身 X | 遮蔽最远机身 X | 界内四足清阶 |
| --- | ---: | ---: | --- |
| 12 mm | 2.395 m | 1.285 m | 真实扫描 6.66 s |
| 25 mm | 0.980 m | 0.990 m | 两支均未清阶 |
| 45 mm | 0.551 m | — | 真实扫描未清阶 |
| 80 mm | 0.525 m | — | 真实扫描未清阶 |

在两支较早的首次碰撞之前，12 mm 组前足球心相对机身的最大 X／Z 差为 61／50 mm，25 mm 组为 87／76 mm。这些差异包含步态时机和位置的共同变化。12 mm 的固定场景测到了清阶收益，25 mm 的两支均未清阶。

```sh
uv run --locked python tools/eval_perceptive_gentle_stage.py "$weight" "$out/12-real" --stair-rise-mm 12
uv run --locked python tools/eval_perceptive_gentle_stage.py "$weight" "$out/12-masked" \
  --stair-rise-mm 12 --flat-forward-height
```

### 同规程的纯本体参照

用公开纯本体 Demo 重放同一套四级台阶。四条路线的场景参数、种子与三段指令均和前视真实分支一致。纯本体四条均完成 400 步、界内到达，无摔倒。清阶时间见下表。

| 台阶高度 | 第一阶段真实前视 | 纯本体 Demo |
| --- | ---: | ---: |
| 12 mm | 6.66 s | 3.96 s |
| 25 mm | 未清阶 | 4.08 s |
| 45 mm | 未清阶 | 4.78 s |
| 80 mm | 未清阶 | 6.52 s |

两种权重的训练配方和进度不同。此表用于衡量第一阶段权重与当前纯本体参照的能力差距。前视输入的因果对照仍来自同一前视权重的真实与遮蔽回放。四级台阶均为固定开发路线，原 #372 高台阶判定另见完整开发复跑。[四条纯本体轨迹及匹配数据](https://github.com/Mtrya/go2-stride/releases/tag/go2-446-stage1-stair-proprio-reference)

### 首触后切换前视输入

在同一个 12 mm 场景中，用同一份种子 1 权重做两条补充回放。一条从真实扫描起步，在首次足端碰撞后的第一个控制边界切成平地读数。另一条从平地读数起步，在自身首次碰撞后恢复真实扫描。两条回放切换前各自与同输入基线的速度和足端轨迹逐行一致，共核对 129 和 130 个控制步。

| 前视输入 | 切换时刻 | 四足清阶 | 最远机身 X |
| --- | ---: | ---: | ---: |
| 全程真实 | — | 6.66 s | 2.395 m |
| 全程遮蔽 | — | 未清阶 | 1.285 m |
| 真实 → 遮蔽 | 2.58 s | 7.12 s | 2.202 m |
| 遮蔽 → 真实 | 2.60 s | 6.70 s | 2.298 m |

两条切换回放都跑满 400 步、界内到达且未摔倒。该场景中，即使接触后去掉真实扫描，接触前真实扫描形成的运动状态也能支持清阶；即使接触前一直遮蔽，接触后恢复真实扫描也能完成路线。两次干预从不同接触状态分叉，结果限于这一份权重和固定 12 mm 场景。 [逐帧轨迹与核验脚本](https://github.com/Mtrya/go2-stride/releases/tag/go2-446-stage1-stair-contact-switch)

```sh
uv run --locked python tools/eval_gentle_stair_contact_switch.py \
  "$weight" "$out/12-real/summary.json" "$out/12-real-to-masked"
uv run --locked python tools/eval_gentle_stair_contact_switch.py \
  "$weight" "$out/12-masked/summary.json" "$out/12-masked-to-real"
```

### 同一状态下的关节目标响应

沿真实扫描轨迹，在首次足端碰撞之前，每个控制步用原有观测和一份只替换 160 个高程读数的观测各推理一次。替代读数为同一时刻基座下的高度查询，保留指令、本体观测和上一动作。两次输出均经策略的有界动作映射得到 12 个关节目标。仿真继续执行原动作，速度和足端轨迹与此前真实组逐字节一致。

| 台阶 | 首触前状态数 | 关节目标 RMS 差中位数 | 最大逐帧 RMS 差 |
| --- | ---: | ---: | ---: |
| 12 mm | 129 | 38.0 mrad | 167.9 mrad |
| 25 mm | 122 | 57.1 mrad | 226.4 mrad |

25 mm 组的单步响应更大，两条闭环分支仍未清阶。对这个固定权重，动作对前视输入敏感的程度与清阶结果可以分开评估。 [逐步关节差及复跑资料](https://github.com/Mtrya/go2-stride/releases/tag/go2-446-stage1-same-state-actions)

```sh
for height in 12 25; do
  uv run --locked python tools/probe_gentle_stair_actions.py \
    "$weight" "$out/$height-actions" --stair-rise-mm "$height"
done
```

## 训练中途归档

在训练开始后，可在另一终端等待第一个计划保存点。输入同一运行的输出目录、更新次数和新的归档路径。脚本校验完整日志、更新计数和权重配置，给出可回载的权重与 SHA-256。

```sh
uv run --locked python tools/archive_training_checkpoint.py \
  "$run" 100 "$backup/gentle-seed1-0100.tar.gz" --wait-seconds 3600
gh release upload "$release_tag" "$backup/gentle-seed1-0100.tar.gz" --repo Mtrya/go2-stride
```

上传目标是本次运行已有的 Release。第 200、300 次及续训阶段使用各自的归档文件名。归档保存权重、有效配置和该检查点之前的训练日志。云会话被回收后，可从 Release 取回权重做 MuJoCo 回放或通过 `--init-policy` 开始下一阶段。
