# 四布局冻结候选的独立 MuJoCo 验收

[#344](https://github.com/Mtrya/go2-stride/issues/344) 在独立 Colab CPU 对 [#338 冻结权重](obstacle-layout-curriculum.md)复跑，先用 GitHub Release 下载并核对 SHA-256 `8a878045823f16717075839104eff9f8bf89534c640df90c256cdae2a9f288ab`。使用 [固定源码](https://github.com/Mtrya/go2-stride/commit/4e96c4ff171a8335355e9d41f57c4a7914acbad1)、锁定的 MuJoCo 4.1.0 及同一 Go2 模型。预留场景在权重冻结之后执行。

## 开发复跑

十条开发地形和十段地形停步全部通过。中速前进在 300 帧中有 88／85 帧独占对角支撑及 90 帧双后足支撑，组内对角足落地间隔为 60 ms。独立平地结果是 9/10 路线、21/22 停步。唯一差异是左原地转。右转、横移、前后组合和重起步判定均保持。

| 左转 +0.40 rad/s | 训练 VM 回放 | 独立 CPU 回放 |
| --- | ---: | ---: |
| 实测偏航中位数（rad/s） | +0.367 | +0.375 |
| 左后足完整摆动 | 2 | 0 |
| 松杆平面速度中位数（m/s） | 0.078 | 0.085 |
| 路线、停步 | 均通过 | 均未通过 |

两边均无摔倒。起步停稳段各轴速度中位数之差小于 0.01 mm/s 或 0.01 mrad/s，至运动段出现足端与速度差异。左转训练 VM 与 CPU 的最终横向位置相差约 64 mm。两端原始轨迹独立重算与原判定一致。 [针对松杆与换步的对照](https://github.com/Mtrya/go2-stride/issues/345)

## 原固定预留规程与新变体

原规程沿用 `held-out` 种子 1619。四条都存活并停稳，整体通过 3/4。额外两条在 [#27](https://github.com/Mtrya/go2-stride/issues/27#issuecomment-7445852833) 登记后复跑，未参与训练或选权重。两条均通过。以下误差为全程前向速度 RMSE。

| 常规路线 | 到达终点 | 四足清障 | 前向 RMSE（m/s） |
| --- | ---: | ---: | ---: |
| 原平地 | 2.98 s | — | 0.092 |
| 原 10° 坡 | 6.22 s | — | 0.061 |
| 原 50 mm 台阶，踏面 0.26 m | 未达到 | 未清障 | 0.140 |
| 原上限 60 mm 障碍 | 8.28 s | 8.56 s | 0.084 |
| 新 50 mm 台阶，踏面 0.27 m | 7.64 s | 7.34 s | 0.111 |
| 新上限 60 mm 障碍，种子 2453 | 9.24 s | 9.52 s | 0.092 |

原台阶末段机身 X 为 1.794 m，距 1.890 m 终点仍有约 0.096 m，四足也尚未全过末级。新台阶保持相同每级高度，更换踏面后达标。新原两条障碍均四足清障并停稳。

大杆量规程独立评估八次，均有摔倒。每次完整记录 150 帧 `(1.0, 0.5, 1.5)`，原预留平地、坡面、台阶、障碍的摔倒时刻分别为 2.18、4.30、3.26、2.66 s，摔倒前组合段的偏航中位速度分别为 +0.785、+0.835、+0.741、+1.390 rad/s。现场手柄演示仍归 [#334](https://github.com/Mtrya/go2-stride/issues/334)。

## 复跑

[独立验收发布](https://github.com/Mtrya/go2-stride/releases/tag/four-layout-offline-acceptance-cpu)包含场景、固定输入、轨迹、评估与独立复算代码。解压 `acceptance-v2-bundle.tar.gz`，把 `source.tar.gz` 解压到工作目录，将 `acceptance-input/` 和 [冻结权重](https://github.com/Mtrya/go2-stride/releases/download/obstacle-layout-main-candidate-l4/policy-0060.pt) 放入同一源码目录。

```sh
uv sync --locked --no-install-project --no-dev --python 3.13
bash acceptance-input/run.sh
```

## 第二次独立 CPU 复跑

[#347](https://github.com/Mtrya/go2-stride/issues/347) 在另一台 Colab CPU（AMD EPYC 7B12）重新运行同一份权重、锁定版本和全部固定输入。平地 10/10、停步 22/22、开发地形和其停步均 10/10。左原地转左后足有 5 次完整摆动，末段平面速度中位数为 0.062 m/s。第一份独立 CPU 的 0 次和 0.085 m/s 均保留。

| 常规路线 | 第一份独立 CPU | 第二份独立 CPU |
| --- | --- | --- |
| 原平地 | 2.98 s 到终点 | 2.98 s 到终点 |
| 原 10° 坡 | 6.22 s 到终点 | 6.20 s 到终点 |
| 原 50 mm 台阶 | 未到终点，未清障 | 7.36 s 清障，7.56 s 到终点 |
| 原上限 60 mm 障碍 | 8.56 s 清障 | 8.22 s 清障 |
| 预登记新台阶 | 7.34 s 清障 | 7.78 s 清障 |
| 预登记新障碍 | 9.52 s 清障 | 8.94 s 清障 |

第二次复跑原预留规程 4/4、新变体 2/2，六趟均存活并停稳。八条极端规程仍全部有摔倒，原预留四场景仍在 2.18、4.30、3.26、2.66 s 摔倒。当前得到两套独立证据，证明同一冻结 Actor 可以通过完整常规路线，并记录了左转窄裕量和原预留台阶对运行环境的敏感性。 [第二次复跑配置及逐帧轨迹](https://github.com/Mtrya/go2-stride/releases/tag/four-layout-cross-cpu-repeat) · [当前候选的开发视角录像](https://github.com/Mtrya/go2-stride/releases/download/obstacle-layout-main-candidate-l4/layout-candidate-videos.tar.gz)

## 键盘优先的实时验收

#334 和 #27 使用同一发布权重，在 Colab Intel Xeon 2.20 GHz CPU 的 X11 桌面启动实际 GLFW 视窗。鼠标点击窗口并核对焦点，X11 按键事件经正常键盘入口到达策略。录制原窗口和同次 `trace.jsonl`。从冻结候选的预设加载，四类场景使用 `held-out`。运行源码为 `0bbc25d`，MuJoCo 4.1.0、PyTorch 2.15.0+cu132、20 ms 控制周期。原始窗口录屏按墙钟显示，评分与下表的路线时刻使用仿真时间。标准 `--replay` 逐帧复跑的机身坐标与实时数据完全一致。 [实时验收源码](https://github.com/Mtrya/go2-stride/commit/0bbc25d8ad111fa3fce6d0f152b68ecc087e13dd) · [冻结权重](https://github.com/Mtrya/go2-stride/releases/download/obstacle-layout-main-candidate-l4/policy-0060.pt)

| 操作 | 按键送入的命令 | 末段实测速度中位数 |
| --- | --- | --- |
| 精确档前进 | `Shift+W`，纵向 +0.35 m/s | +0.408 m/s |
| 全速档前进 | `W`，纵向 +1.00 m/s | +0.929 m/s |
| 按住前进时停步 | `W+Space`，三轴归零 | 平面速度 0.022 m/s |
| 后退 | `Shift+S`，纵向 −0.35 m/s | −0.387 m/s |
| 左／右原地转 | `Shift+Q`／`Shift+E`，偏航 ±0.525 rad/s | +0.493／−0.481 rad/s |
| 三轴组合 | `Shift+W+A+Q`，(+0.350, +0.175, +0.525) | (+0.407, +0.144, +0.538) |

松开左转、右转、三轴组合后的末段平面速度分别为 0.070、0.052、0.012 m/s，均低于原 0.08 m/s 门槛。`W+S` 将纵向指令抵消，`R` 复位，`Tab` 依次切换四类地形。键盘与摇杆同时输入的分支在同一个实际窗口中另测。给 GLFW 输入边界注入恒定前进的模拟摇杆值时，横移键能接管，`W+S` 可归零，松键后摇杆恢复，`Space` 也能归零。摇杆轴映射另有回归测试。

录像逐帧可见精确档中速前进时的对角交替，也可见两后足同时着地。精确前进的稳定段共 149 帧，FL/RR 与 FR/RL 独占支撑各 39／38 帧，后足独占支撑 46 帧。四足连续接触时的平面速度中位数为 0.048／0.063／0.023／0.023 m/s（FL／FR／RL／RR）。前足落脚偶有短促滑动，转向的步幅比直行更短。

| 预留场景 | 到终点（s） | 四足清障（s） | 停步末段平面速度（m/s） |
| --- | ---: | ---: | ---: |
| 10° 坡面 | 6.16 | — | 0.012 |
| 50 mm 台阶 | 6.74 | 6.64 | 0.009 |
| 60 mm 障碍布局 | 8.26 | 8.18 | 0.009 |

台阶在首轮已清障并到达终点，继续按 `Shift+W` 后在平台远端跌落（11.66 s，机身 `x=3.96 m`）。录像保留了该次失效。在原场景复录中，键盘在清障后到达预设松键位置才释放，机器人停在平台上。坡面和障碍的原窗口回放均完成并停稳。[原始窗口录像](https://github.com/Mtrya/go2-stride/releases/download/four-layout-keyboard-acceptance/keyboard-live.mp4) · [台阶清障和停步复录](https://github.com/Mtrya/go2-stride/releases/download/four-layout-keyboard-acceptance/stairs-stop.mp4)

极端组合另行记录。平地 `W+A+Q` 保持 (+1.0, +0.5, +1.5)，实测偏航在摔倒前 20 帧中有 19 帧为正，峰值 +1.474 rad/s。障碍 `W+D+E` 保持 (+1.0, −0.5, −1.5)，在障碍区很快摔倒，短暂的摔倒前偏航没有稳定转向目标方向。两次摔倒后按住键的余下采样仍记录原三轴指令。常规跟踪以上表为准，固定极端场景的结果见前节。 [平地满量组合原窗口录像](https://github.com/Mtrya/go2-stride/releases/download/four-layout-keyboard-acceptance/full-command.mp4)

从仓库根目录启动预设并录制会话。点击窗口聚焦，`Shift` 走精确档，台阶清障后松键或按 `Space`。回放导出机身、四足和地形指标。

```bash
uv run --locked python tools/demo.py --preset four-layout --split held-out --session-dir runs/keyboard-demo
uv run --locked python tools/demo.py --replay runs/keyboard-demo --no-video
```

发布含原始 X11 事件时间、同次 `trace.jsonl`、会话配置、复算脚本和机身／足端 CSV。 [现场验收产物](https://github.com/Mtrya/go2-stride/releases/tag/four-layout-keyboard-acceptance)
