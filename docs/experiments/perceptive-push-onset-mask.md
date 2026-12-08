# 同一前视策略在真崎岖地形的横推对照

## 问题与判据

在 [#409](https://github.com/Mtrya/go2-stride/issues/409) 的联合训练权重交付前，用已有 Demo 策略检验 35 N 横推发生后，前视地形形状对跟踪和恢复有何作用。之前的[验证](https://github.com/Mtrya/go2-stride/releases/tag/go2-409-lateral-push-pair)测量了两份不同策略各自的横推响应。这里固定同一权重，在施力开始时才改变前视输入，并给两种前视条件都配一条无外力对照。Miki 等人的[受控感知干预](https://leggedrobotics.github.io/rl-perceptiveloco/#robustness-evaluation)启发了固定策略、只改传感输入的设计。

以仓库的分段速度和转向跟踪判据评分。相对各自的无外力轨迹，测世界坐标系横移峰值和持续速度恢复时间。恢复时间从施力结束计起，要求横向速度差在 ±0.10 m/s 内连续保持 0.50 秒。

## 运行配置

- 验证代码 [438aec8](https://github.com/Mtrya/go2-stride/commit/438aec879a369e28ad83a8b718e26d833a566cde)。采用固定开发集的 `push-left`，真崎岖种子 4919，地形起伏 0.12 m。Go2 Menagerie 模型提交 `79a68d43c43bf2a2b281495be4c0fe7759506db2`。
- [既有 Demo Release](https://github.com/Mtrya/go2-stride/releases/tag/go2-perceptive-terrain-commands) 的 `perception-terrain-command-results.tar.gz` 提供 `policy-0100.pt`，SHA-256 为 `852a387c94ce5d8094fe238e6a59f0a5874caebc894269b337437d8163987e94`。
- Python 3.13.17、Torch 2.15.0+cpu、NumPy 2.5.5、Node 24.22.3、MuJoCo WASM 4.1.0。使用仓库的 Python 策略与评分逻辑，由官方 WASM 物理引擎推进。横推沿世界坐标 +y，2.30 秒开始、持续 0.16 秒。屏蔽组从控制步 115（零基序号）开始，用质心下方探针的高度填充所有前视探针，持续至回放结束。
- 将[可复现归档](https://github.com/Mtrya/go2-stride/releases/tag/go2-409-push-onset-mask)解压，并把 npm 包 `@mujoco/mujoco@4.1.0` 的 `package/` 解在归档脚本旁。准备与验证提交匹配的 Python 环境及模型缓存后，从项目根目录执行下列命令。环境变量 `GO2_STRIDE_CACHE_DIR` 可指定模型缓存位置。

```sh
npm pack @mujoco/mujoco@4.1.0
tar -xzf mujoco-mujoco-4.1.0.tgz -C "$ARCHIVE"
uv run --locked python "$ARCHIVE/run_push_onset_mask.py" "$PWD/src" "$(uv run --locked python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" "$PWD" "$CHECKPOINT" "$OUTPUT"
python "$ARCHIVE/audit_push_onset_mask.py" "$ARCHIVE"
python "$ARCHIVE/audit_push_onset_mask.py" "$OUTPUT"
```

## 结果

四组均完成 515 步和规定路线，无摔倒。施力前 115 步的速度、机身及四足轨迹逐行相同。真实前视的两组与上次发布的六份 CSV 字节相同。跟踪误差取仓库 `impulse` 阶段的评分窗，按 `vx / vy / yaw` 报告，单位分别为 m/s、m/s、rad/s。

| 前视输入 | 无推 → 有推的 RMSE | 相对无推横移峰值 | 相对无推的速度恢复 | 有推判定 |
| --- | --- | ---: | ---: | --- |
| 真实地形 | 0.040 / 0.047 / 0.065 → 0.113 / 0.056 / 0.058 | 0.160 m | 1.04 s | 通过 |
| 施力时屏蔽地形形状 | 0.098 / 0.080 / 0.072 → 0.602 / 0.270 / 0.453 | 0.234 m | 1.08 s | 三项跟踪超限 |

## 结论

在本条路线、该 Demo 权重和该施力时机下，保留前视地形形状使横推后的跟踪通过，横移峰值减少约 7.3 cm。两种输入下恢复计时仅差 0.04 秒。屏蔽组的即时横向速度峰值差甚至略小，主要差异发生在力撤掉后的响应。证据覆盖一次开发场景的同权重干预，推广到其他地形、施力方向和 #409 正式权重仍需各自复跑。
