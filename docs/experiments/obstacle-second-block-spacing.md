# 55 mm 开发障碍第二块位置的配对回放

[#203](https://github.com/Mtrya/go2-stride/issues/203) 检查 #26 的 55 mm 障碍停滞对第二块纵向位置的敏感性。#173 在原布局看到机身推进中断和四足停止摆动。#172 对照的另一布局在块高、块宽和间距上都有变化。离散落脚实验提示几何变化会改变可用支撑，本轮固定地形其余参数，直接比较第二块位置变化后的轨迹。 [原停滞分析](obstacle-55mm-failure-mechanism.md) · [离散地形实验](https://www.nature.com/articles/s41467-024-47443-w)

## 配置与复跑

使用 #26 的 `training-v2/policy-0600.pt`，SHA-256 为 `e54532e91674cc9c54f4750a72f7711e2d1b1a7028fb14976d856a39e4512cbc`。Ubuntu CPU 使用锁定的 MuJoCo 4.1.0。同一出生状态、规则指令和开发种子 103。对 55 mm 场景逐次只移动第二块的 x 坐标，原位置为 1.11409 m，负值朝起点。30 mm 场景是同种子的低障碍对照。逐项比对场景 XML、指令和路线边界，从机身轨迹复算到终点时刻，从足端球心与半径复算四足清障。 [候选权重](https://github.com/Mtrya/go2-stride/releases/tag/terrain-curriculum-scaled-continuation) · [后台运行](https://github.com/Mtrya/go2-stride/actions/runs/47415656494)

```bash
git switch --detach obstacle-second-block-spacing-cpu
fixture=/path/to/obstacle-second-block-spacing
scratch=$(mktemp -d)
(cd "$fixture" && sha256sum -c source-sha256.txt)
uv run --locked python "$fixture/run.py" "$fixture/policy-0600.pt" "$scratch/result"
python "$fixture/audit-obstacle-spacing.py" "$scratch/result"
```

## 结果

六次回放均无摔倒。五条 55 mm 回放的首次接触均为 1.930 s，右前足接触第一块。表中四足清障按四个足端碰撞球全部越过末块远边计算。

| 场景 | 第二块移动（mm） | 机身到终点（s） | 四足清障（s） | 最终 x（m） |
| --- | ---: | ---: | ---: | ---: |
| 30 mm | 0 | 5.76 | 5.70 | 3.986 |
| 55 mm | −60 | 7.76 | 7.70 | 3.013 |
| 55 mm | −30 | 7.16 | 7.12 | 3.278 |
| 55 mm | 0 | — | — | 1.153 |
| 55 mm | +30 | — | — | 1.608 |
| 55 mm | +60 | 6.80 | 6.68 | 3.412 |

原位置在末秒的前进速度中位数为 −0.005 m/s。+30 mm 组停得更远，末秒也只有 −0.007 m/s。其余三个位置均解除停滞，且到达终点前保持在路线侧界内。

## 结论

同一策略在该开发布局中对第二块的纵向位置敏感。30 mm 量级的局部几何变化就能改变完整清障，且结果随移动方向和幅度变化。这为训练时扩展开发布局覆盖提供依据。样本限于一份固定策略、一个布局和一个指令序列，接触及控制细节仍有待验证。工单 #201的新权重也已在未移动第二块的原布局通过。 [原始轨迹与复核](https://github.com/Mtrya/go2-stride/releases/tag/obstacle-second-block-spacing-cpu) · [工单 #201权重](https://github.com/Mtrya/go2-stride/releases/tag/terrain-candidate-flat-commands-cpu)
