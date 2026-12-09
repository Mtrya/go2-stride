# 台阶专用进度门控

[#523](https://github.com/Mtrya/go2-stride/issues/523) 把 [#519](https://github.com/Mtrya/go2-stride/issues/519) 的地形 crossing 进度门控限制到 **stairs crossing**，检验台阶收益能否与坡面/崎岖/停步行为解耦。全地形门控曾把台阶路线跑通但末段摔倒，并拖累 `ramp`/`obstacles`/`rubble`/摩擦地形。

## 方法

- 从阶段 C `policy-0900` 续训 400 次，只对 `terrain.kind == stairs` 的 crossing 开门控（`configs/perceptive-v2-stage-c-stairs-gate.toml`），其余与 #519 相同。
- 开发集 0400，`--split dev --no-video`。

## 结果

- 开发集 **10/17**：通过 `stand`、两组停步、`walk-and-trot`、`running-stop`、`speed-change`、`six-directions`、`push-left`、`high-friction`，补充 `ramp-platform` 通过。
- `stairs`：**没有摔倒**，695 步跑满，基座到 x=0.868 m、z=0.433 m，首次接触 1.14 s；停在第二级附近，路线仍未完成。相比阶段 C 的 x≈0.58 m 有进展，但没有复现全地形门控的整条路线。
- `ramp` 只差 `finish/vx_rmse`；`rough` 与 `low-friction` 仍差 `terrain-stop` 的四足着地/抬脚；`obstacles`、`rubble`、`push-forward` 仍失败。
- 训练末次 reward 2.407、falls 1、停滞终止 17；台阶最高档 crossing/failure 246/665（2.7），障碍 784/347（0.44）。

| 臂 | 开发集 | `stairs` | 其他地形 |
| --- | ---: | --- | --- |
| 阶段 C | 12/17 | 停在 x≈0.58 m | `ramp`、`rough` 通过 |
| 全地形门控（#519） | 9/17 | 路线完成，x=3.856 m，末段摔倒 | 只剩 `rough` |
| 台阶专用门控 | 10/17 | 无摔倒，x=0.868 m，停在第二级 | `ramp` 只差 finish 速度；`rough`/`low-friction` 仍差停步 |

## 结论

- 限制门控范围确实避免了全地形门控的末段摔倒，并把台阶进展从 x≈0.58 m 推到 0.868 m；但路线仍未完成，且 `terrain-stop` 在 `rough`/`low-friction` 上仍有退化。门控对共享策略的全局影响没有完全隔离。
- 两个门控臂合起来说明：进度门控能打破停车并让策略真正上台阶，但“稳定完成整条台阶路线 + 保住其他地形停步”还需要额外训练信号；单纯改门控范围在“摔倒”和“停在第二级”之间取舍。
- 下一步优先：扫 #519 全地形门控臂的 0200/0300 检查点，看是否有“路线完成且不摔倒”的中间检查点；若无，再考虑台阶末段课程或停步课程。

## 产物

- `v2c-stairsgate.tar.gz`：全部检查点、训练日志、`config.json`
- `v2c-stairsgate-dev.tar.gz` 与 `stairsgate-dev-summary.json`：开发集原始 CSV 与汇总
