# 纯本体 v3 的具名 Demo 入口

## 问题与交付

[#492](https://github.com/Mtrya/go2-stride/issues/492#issuecomment-7561887198) 已确认发布的纯本体 v3 作为本体基线，但主线 `7a332b0` 的 `proprioceptive` 别名仍指向旧 `go2-proprioceptive-kinematic-height`。本次 [#582](https://github.com/Mtrya/go2-stride/issues/582) 新增 `proprioceptive-v3` 预设并将该别名移到冻结的 v3 权重，保留 `proprioceptive-run-rough` 供历史复跑。

交付判据是正常具名入口选择正确发布文件、核验摘要后可运行，并能重用缓存。本轮不训练，不用开发结果选择新权重，不运行预留集。前视默认和 `latest` 标记不在本次范围。

## 权重与环境

- 发布：[go2-556-proprio-v3](https://github.com/Mtrya/go2-stride/releases/tag/go2-556-proprio-v3)，独立文件 `policy-1600.pt`，1,553,566 字节。
- 发布资产 digest、独立 API 下载及 Demo 首次下载后的缓存文件均为 SHA-256 `5dae5c71fbeaa2b0a9726b68e4d0edb71b0e769cc283bf0eeb017c25c864b8da`。
- 权重加载确认：Actor 46 维、无前视；高度范围 `[0.20, 0.32] m`、前向指令上限 `2.8 m/s`。命令上限不代表所有运动组合已达标。
- Windows，Python 3.13.18、MuJoCo 4.1.0、Torch 2.15.0+cpu；复用已有锁文件依赖和固定 Menagerie 模型 `79a68d43c43bf2a2b281495be4c0fe7759506db2`，未重装 Python 依赖。
- 固定评估器为 `7a332b0`，使用本 PR 的预设；原权重未修改。首次下载通过官方 GitHub CLI 2.106.1 和已有授权完成，另一次缓存运行没有提供 GitHub 凭据。

## 从实际入口验证

在已登录仓库的桌面环境执行：

```sh
uv run --locked go2-demo --list
uv run --locked go2-demo --policy proprioceptive --smoke-steps 20
```

独立缓存首次运行打印 `Mtrya/go2-stride@go2-556-proprio-v3 (policy-1600.pt)` 和完整 SHA-256。平地、坡面、台阶、障碍、连续起伏及碎块六种场景分别完成 20 个有限控制步。再次从相同入口使用已核验缓存，六种场景也均完成。列表显示 `proprioceptive` 与 `proprioceptive-v3` 均指向新发布，旧具名预设仍可选择。短 smoke 只证明加载和仿真链路可运行，地形能力另由固定验收判断。

回归：`pytest tests/test_demo.py tests/test_demo_entry.py -q` 为 11 项通过，覆盖实际解析/缓存、文件摘要校验、场景调度和录制重放路径；`ruff check .` 与 `git diff --check` 通过。已有入口测试的目标发布断言同步更新。

## 冻结权重的开发复跑

```sh
uv run --locked python tools/eval_acceptance.py policy-1600.pt dev --split dev --no-video
```

本机结果 **11/21**，原 17 项子集 **9/17**，与 #492 最近的同 SHA CPU 记录一致。补充的 `ramp-platform` 通过，`extreme` 失败，两者均不计入 21 项总数。未把它们或不同权重的最好结果相加。

| 分组 | 本次结果 |
| --- | --- |
| 站立与停步 | `stand`、`stop-after-lateral`、`stop-after-yaw` 通过 |
| 速度 | `walk-and-trot`、`running-stop`、`high-speed-whip`、`high-speed-slalom` 通过；`speed-change`、`six-directions` 失败 |
| 高度 | `height` 仅低姿行走的前向速度 RMSE 失分（0.153 m/s）；蹲下、起立、低姿行走和行走中起立的高度 RMSE 为 6.2 / 18.5 / 14.0 / 9.0 mm |
| 地形 | `ramp`、`rough` 通过；`stairs`、`obstacles`、`rubble`、`ramp-sprint-through`、`terrain-straight-through` 失败 |
| 扰动 | `push-left`、`high-friction` 通过；`push-forward`、`low-friction` 失败 |

因此这次修复让已发布本体基线可从具名入口直接体验，没有提高该权重的验收成绩，也没有证明双核心总体目标完成。基线训练方法及既有录像见 [v3 训练记录](proprio-v3-training.md)。

## 共享证据

同一 [v3 Release](https://github.com/Mtrya/go2-stride/releases/tag/go2-556-proprio-v3) 的 `go2-582-demo-v3-validation.tar.gz` 保存本次固定开发汇总、身体/足端原始 CSV、首次下载和缓存运行日志、列表输出、测试及 lint 日志、环境与摘要信息。权重沿用原发布，不重复打包。
