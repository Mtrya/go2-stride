# 从门控臂关门控巩固台阶行为

[#530](https://github.com/Mtrya/go2-stride/issues/530) 检验 [#519](https://github.com/Mtrya/go2-stride/issues/519) 门控臂学到的爬台阶动作能否在原始奖励下保留并恢复其他地形：从全地形门控臂的 `policy-0400`（路线完成但末段摔倒）出发，关闭门控、其余与阶段 C 相同，续训 200 次。

## 方法

- 起点：`go2-519-progress-gate` Release 的 `v2c-gate/policy-0400.pt`；
- 配置：[configs/perceptive-v2-stage-c-gate-consolidate.toml](../../configs/perceptive-v2-stage-c-gate-consolidate.toml)（阶段 C 原始奖励，门控关闭）；
- 1024 环境、seed 1、T4、200 次；开发集 0200，`--split dev --no-video`。

## 结果

- 开发集 **12/17**，回到阶段 C 的水平：通过 `stand`、两组停步、`walk-and-trot`、`running-stop`、`speed-change`、`six-directions`、`ramp`、`rough`、`push-left`、`push-forward`、`high-friction`，补充 `ramp-platform` 通过；失败 `height`、`stairs`、`obstacles`、`rubble`、`low-friction`、`extreme`。
- 训练末次 reward 2.498、falls 1、停滞终止 3；台阶最高档 **838 crossing / 54 failure（0.064）**，障碍 607 / 160（0.26）。爬台阶能力在原始奖励下保留下来，且训练中的台阶成功率大幅提高。
- 开发集 `stairs`：`route_completed = True`，x=3.767 m。前四段有完整评分窗口，其中 `approach`（爬台阶时 vx RMSE 0.198 m/s）与 `terrain-stop`（未停住，四足着地 12%、9 次抬脚）未通过；`finish`/`stand` 因第 517 步（10.3 s）摔倒没有评分窗口。原始原因见发布 summary，对照分析见 [stairs-platform-geometry.md](stairs-platform-geometry.md)。

## 诊断：摔倒发生在平台边缘之后

- 场景：台阶顶约 x=1.61 m，`ramp_platform_m = 2.0`，平台末端约 x=3.61 m；`finish` 段 6 s × 0.5 m/s 从 x≈1.5–1.9 m 需要约 3 m，终点超过平台。
- `velocity.csv`：8–10 s x 到 3.61、z≈0.75；10–12 s x 到 3.77、z 掉到 0.38、实测 vx 0.90、`proj_gravity_z` −0.49。与“完成路线后继续执行前进指令、走出平台边缘”一致。
- 也就是说，`stairs` 用例目前把“爬完 120 mm 台阶”和“在 2 m 平台上继续 6 s 的前进指令”绑在一起；真正完成路线的策略要么走出平台摔倒，要么减速而违反 finish 速度。详见 [#532](https://github.com/Mtrya/go2-stride/issues/532)。

## 结论

- 关闭门控巩固 200 次成功保留了门控臂学到的爬台阶动作：训练最高档台阶 failure/crossing 从 #519 的 1.8 降到 0.064，开发集回到 12/17，并且 `stairs` 首次在原始奖励下完成路线（x=3.767 m）。
- 该检查点仍然不是“stairs 用例通过”，因为 finish 段走出了平台；但这更像验收场景/口径问题，而不是爬台阶能力不足。在 #532 的口径决定前，应把“路线完成”和“用例通过”分开读。
- 综合开发集 12/17 与阶段 C 持平；它的价值在台阶行为。是否作为台阶专用候选交给 #492，等团队对 #532 的决定。

## 产物

- `v2c-consolidate.tar.gz`：全部检查点、训练日志、`config.json`
- `v2c-consolidate-dev.tar.gz` 与 `consolidate-dev-summary.json`：开发集 CSV 与汇总
