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
