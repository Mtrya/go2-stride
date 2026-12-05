# 平地横移与后退组合的换脚参考

[#300](https://github.com/Mtrya/go2-stride/issues/300) 复核 [#299 的仅接令第 100 次权重](https://github.com/Mtrya/go2-stride/releases/tag/left-turn-reference-windows-t4) 所缺的横移与后退组合参考。每条回放从 MuJoCo 标准站姿开始，先停 1 s，再持续给定指令 6 s，最后归零 1 s。左右横移使用 [#152 收紧停步的第 30 次权重](https://github.com/Mtrya/go2-stride/releases/tag/scaled-flat-stop-tracking-cpu)，后退组合使用 #299 覆盖持续阶段的第 50 次权重。三份权重的关节顺序、名义位置、20 ms 控制周期、PD 增益、动作幅度和观测尺度一致。由原始机身和逐足 CSV 独立复算，六次回放的 18 段判定一致。

| 指令 | 参考实测后半段 vx／vy／wz | 候选四足完整摆动 | 参考四足完整摆动 | 原缺摆足最长支撑（候选／参考） |
| --- | --- | --- | --- | --- |
| 左移 | −0.013／+0.321／+0.151 | 0／25／31／22 | 18／3／40／46 | 左前 6.00／0.10 s |
| 右移 | −0.019／−0.297／+0.144 | 4／28／29／1 | 37／51／13／28 | 右后 0.52／0.20 s |
| 后退组合 | −0.375／−0.214／−0.328 | 0／36／37／30 | 13／33／34／3 | 左前 6.00／0.42 s |

线速度单位为 m/s，偏航角速度单位为 rad/s，摆动顺序为左前、右前、左后、右后。三条参考的速度、逐足摆动与首尾停步均通过固定判据，录制到的动作及上一动作均在目标接口的范围内。

固定参考观测上，候选的左前足动作 RMS 差在左移接令和后续阶段分别为 0.667、0.723，右移右后足为 0.752、0.663。后退组合的左前足动作 RMS 差只有 0.072、0.075。三足在参考中的完整摆动中位时长均为 40 ms，参考的两向横移还带有约 +0.15 rad/s 偏航。左移参考左前足支撑滑速中位数为 0.188 m/s，高于候选的 0.046 m/s。三条轨迹可提供四足换脚的训练参考，后续回放需要同时检查步态、滑移、横移偏航及原已通过路线。 [三份参考、逐帧轨迹和复跑脚本](https://github.com/Mtrya/go2-stride/releases/tag/flat-swing-references-mujoco)

按 [录制时的代码](https://github.com/Mtrya/go2-stride/commit/96bc44518cbb76b2363feb9a2c78aad9f7cbbc2c) 检出仓库。把发布中的 `lateral-reference-replay.py` 解包到 `repro`。从 #299 发布取 `policy-entry-0100.pt`，从同发布的对照归档取 `sustained/policy-0050.pt`，从 #152 发布取 `policy-0030.pt`。

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl
PYTHONPATH="$PWD/tools" uv run --locked python "$repro/lateral-reference-replay.py" \
  /path/to/policy-entry-0100.pt /path/to/policy-0030.pt \
  /path/to/sustained/policy-0050.pt /path/to/new-output
```
