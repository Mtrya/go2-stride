# 三挡巡航的起步与离台

发布 0400 以 1.00 m/s 上台阶有两种不同的失败。立即起步会卡在上行段。先站 0.60 s 或 2.00 s 虽能登顶，原演示平台尽头却有 480 mm 的垂直落差，两次都摔倒。用相同速度和起步时刻，出口改为逐级下行后两次均通过。[复核 #629](https://github.com/Mtrya/go2-stride/issues/629) · [硬化 #617](https://github.com/Mtrya/go2-stride/issues/617)

## 问题与判据

固定直行在等待 0.60 s 后从 0.90 提到 1.00 m/s 仍能通过台阶，但演示中有无法通过的反馈。[基准轨迹](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-hardening-cruise-baseline.tar.gz) 对应的台阶包含下行，演示当时只有上行和平台。为区分上行、离台与起步时刻的影响，在两种几何下分别检查登顶、越过平台出口、完成穿越和是否摔倒。若同一起步两侧都登顶而只有一侧通过，单列出口几何的影响。若同一几何不同起步的通过结果翻转，将起步时刻纳入后续验证。

## 方法与复跑

在 `e1f4b2a254649d97cab81b0b7563dc5eec35e55e` 上使用当时的 GitHub 演示标记、[发布归档](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-570-local-rerun.tar.gz) 内的 `policy-0400.pt`（SHA-256 `c53474fdd13bc56afd36e20f6b30fe5ecad297211f38c44cbb17c449890634e2`）以及 `rough-development`，种子 4919。发布训练配置中台阶穿越为 0.45 m/s，障碍为 0.34、0.50、0.75 m/s，连续起伏和碎块为 0.50 m/s。训练中的 `crossing_pause_s` 控制途中暂停，不能据此推断起步等待分布。

本机 Linux CPU、Python 3.13.11、MuJoCo 4.1.0、PyTorch 2.15.0+cu132。用 `go2-demo` 的场景构建入口和 `ForwardGear` 读取三挡速度。每次从同一站姿重置，经过 0、0.60、2.00 或 3.00 s 的零指令后持续直行 8 s。使用演示共用的 `MuJoCoPolicy` 控制器与固定验收评分函数，跌倒即停。这里记录的是脚本输入，现场手柄操作仍需独立验证。没有使用预留集。

四阶各 120 mm，平台从 x=1.61 m 延伸到 3.61 m。登顶以机身到 x=1.81 m 计，另查四足越过上行末阶的时刻。两种出口用同一台阶直行终点 x=4.68 m，要求保持在赛道内、四足清阶且全程不摔。原演示的台阶元数据终点本在 x=1.81 m，这里单独延长测量，未改正式验收。其余三种地形两入口的场景 XML、机器人 XML 和场景元数据逐字节相同，每种起步只跑一次。四条等待 0.60 s 的固定穿越与旧基准的速度、足端和机身 CSV 完全一致。

把 [脚本、标记、轨迹与两段侧视录像](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-third-gear-entry.tar.gz) 解压到 `evidence`，发布归档解压到 `published`。先检出上述代码，再从仓库根目录执行。最后一条命令需要 EGL 和 FFmpeg。证据包 SHA-256 为 `f969b7cd778d0b55c989c990f7d32834a319eab7467eb1745cc98501508ad89c`。

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=src:.
fixture=evidence/cruise-entry
weights=published/go2-570-local-rerun/570-rerun/full/policy-0400.pt
uv run --locked python "$fixture/cruise_entry.py" "$weights" "$fixture/go2-demo.json" replay
uv run --locked python "$fixture/audit.py" replay
MUJOCO_GL=egl uv run --locked python "$fixture/stair_films.py" "$weights" replay
```

## 结果

表中的时间均从重置开始计。每行两种出口登顶和四足清阶的时间相同。

| 等待 | 登顶 / 清阶 | 演示垂直落差 | 固定逐级下行 | 离散障碍 | 连续起伏 | 碎块最远 x |
| ---: | --- | --- | --- | --- | --- | ---: |
| 0 s | 未到 | 卡在 1.40 m | 卡在 1.40 m | 过 | 卡在 1.40 m | 1.38 m |
| 0.60 s | 3.10 / 3.26 s | 5.30 s 摔倒 | 6.10 s 到达 | 越界 | 过 | 2.17 m |
| 2.00 s | 4.46 / 4.64 s | 6.68 s 摔倒 | 7.40 s 到达 | 过 | 过 | 1.34 m |
| 3.00 s | 10.44 / 10.56 s | 只走到 2.34 m | 只走到 2.34 m | 过 | 过 | 1.33 m |

立即起步和等待 3 s 的两对台阶回放全程轨迹一致。另两对首次出现不同状态在 3.84 s 和 5.22 s，此时机身分别位于 x=2.50 和 2.52 m，已走完上行段。原出口在 5.04 s 和 6.42 s 越过平台边缘，随后均在 0.26 s 内发生躯干接触。两次摔倒时俯仰角为 0.96 和 0.99 rad。带下行的场景在 5.06 s 和 6.40 s 越过同一边缘。

等待 0.60 s 的两段 `stairs-0.60/side.mp4` 均为 50 帧每秒，录制时的速度轨迹与计分回放逐字节一致。侧视画面中，原演示的前足越过边缘后向下探，后足仍在平台附近，机身继续前翻直至前端触地。逐级下行时前足先在较低踏面支撑，后足接着下行，机身回到地面继续前进。证据包中的 `demo-contact.png` 和 `fixed-contact.png` 给出相同时刻的抽帧。

障碍等待 0.60 s 时在 x=1.54 m 首次超出 0.35 m 侧界。另两次越侧界发生在已通过 x=2.65 m 终点之后。四次碎块都在赛道内停滞，最后 2 s 的前后净位移绝对值均小于 3 mm，离 x=3.20 m 终点仍有至少 1.03 m。

## 判断

出口几何解释了两次已登顶后的摔倒，仍有两次起步未能在给定时限内走完全程。台阶、障碍和连续起伏都出现了随起步时刻翻转的结果，固定单次起步不足以支撑三挡稳定通过的结论。碎块在四种起步都卡住，需另查接触和控制响应。演示连续上下台阶及旧录制兼容由 [#630](https://github.com/Mtrya/go2-stride/issues/630) 跟进。
