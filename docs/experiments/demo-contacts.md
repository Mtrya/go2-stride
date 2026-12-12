# 演示场景能否避免足端被内部碰撞面夹住？

**同一份发布权重、同一组 24 条直行，原场景完成 12 条，新演示场景完成 24 条。** 原先未走完的 12 条都出现过同足对顶，逐个物理步检查新场景时未检出对顶。两组均未跌倒。这项变化来自 MuJoCo 演示场景，正式验收分数和策略权重保持原样。连续起伏入口仍能看到左前足擦地，局部滑移增加。

[同步录像，33.8 秒](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-demo-contact.mp4) · [按键录制、轨迹、接触解与复跑脚本](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-demo-contact.tar.gz) · [任务 #656](https://github.com/Mtrya/go2-stride/issues/656)

## 问题与判据

[等高接缝](standing-action-reference.md)与[不同级高之间的内部碰撞面](https://github.com/Mtrya/go2-stride/issues/650)都能夹住球形足端。[高度场复核](heightfield-contact-response.md)还发现，足端球体陷入相邻三棱柱后，求解器可能同时给出两个极大的相反法向力。加大训练时的[缓落代价](foot-landing.md)未能解决这个问题。

[事前约定](https://github.com/Mtrya/go2-stride/issues/656#issuecomment-7656856807)要求在保留外露地形、路线终点、原始评分场景和旧录制的前提下，检查三挡直行是否还有夹持。沿用 [#639](https://github.com/Mtrya/go2-stride/issues/639) 的判别方法。在同一 2 ms 物理步、同一只脚上找两处接触，单点法向力均 ≥10 kN，两个单位法向的竖直分量绝对值均 ≤0.1，点积 ≤−0.99。单点反力可互相抵消，不能当成足端合力或真机载荷。额外检查穿入、腾空、支撑滑移和不同起步时机。

## 运行配置

- [原版本](https://github.com/Mtrya/go2-stride/commit/5fb92c2ab73a9a07978c7691ac63799e09856c1f)与[演示修复](https://github.com/Mtrya/go2-stride/commit/b20a80b7c2cea42d5de22424b49f20d3b0b60db0)都使用前视 0400，来自 [go2-570-local-rerun](https://github.com/Mtrya/go2-stride/releases/tag/go2-570-local-rerun)，SHA-256 为 `c53474fdd13bc56afd36e20f6b30fe5ecad297211f38c44cbb17c449890634e2`。
- Linux x86-64 CPU，Python 3.13.11，MuJoCo 4.1.0，Torch 2.15.0+cu132，两线程，控制周期 20 ms。开发场景 `rough-development`，种子 4919。每种地形以 1.00 m/s 直行 8 秒，起步前等 0、0.60、2、3 秒。另在等 0.60 秒后分别以 0.75、0.90、1.10、1.20 m/s 直行 8 秒。共 3 × 8 条，重复使用同一布局。
- 台阶四级，每级高 120 mm、深 240 mm。合并最高踏面与平台，把上行和下行每个低级盒体向较高一级的下方延伸 120 mm。保留较高盒体到底部的实体。旧内侧竖面退入上一级内部，台阶外露轮廓不变。用 6,000 个地面采样点检查形状，净跨越线仍为 x = 1.61 m，逐级下行后的终点仍为 x = 4.68 m。
- 连续起伏和碎块仍用原[三棱柱高度场](https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-hfield)。按[接触优先级](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters)，优先级为 1 的足端球体决定与优先级为 0 的地面之间的接触参数。只在这两种场景的模型副本中把四个足端球体的时间常数由 20 ms 改为 5 ms，覆盖平地接近段。5 ms 来自[维护者的单球例子](https://github.com/google-deepmind/mujoco/issues/2883#issuecomment-3372831457)，高于两倍物理步长。保持阻尼比 1、原阻抗和摩擦。没有用实测材料做标定。

## 结果

| 地形 | 1.00 m/s 四次起步，原 → 新 | 其余四档，原 → 新 | 有过对顶的路线，原 → 新 | 单点峰值，原 → 新 |
| --- | ---: | ---: | ---: | ---: |
| 台阶 | 2 → 4 | 3 → 4 | 3 → 0 | 325.6 kN → 447 N |
| 连续起伏 | 3 → 4 | 2 → 4 | 3 → 0 | 324.5 kN → 500 N |
| 碎块 | 0 → 4 | 2 → 4 | 6 → 0 | 326.4 kN → 588 N |

通过要求在越出车道前到达终点且全程未跌倒。两组各 108,000 个物理步。原场景检出对顶 35,980 步，有 11 条路线末秒的 500 步都检出，另一次台阶夹持在末秒前已解除。原场景 24 份速度与机身位置 CSV 和[早先的等待对照](perceptive-terrain-hardening.md)、[五档对照](crossing-action-reference.md)逐字节相同。43,200 条足部记录的时间、脚名、球心和接触标记也一致。演示回放不输出评测专用的离地高度值。

### 同一状态下看上楼夹持

录像第 1 段为 1.20 m/s 上楼。原解从 1.280 秒出现对顶，每 20 ms 只取最后一步时首次见于 1.298 秒。恢复该步的积分状态和扭矩，右前足球心均在 (0.89082, −0.20195, 0.10820) m。原来第一级盒体向前推 325,413 N，第二级向后推 325,530 N。新几何保留第二级踢面向后的 1,988 N，第一级改为向上支撑 2,149 N。该反事实从旧场景已深陷的位姿开始，表内峰值取自各自独立起跑的闭环轨迹。另两次最高踏面接缝的夹持位姿在新几何上都只剩向上支撑。

新几何仍有软接触压入。按足端球体与地形的最小有力接触距离取负，台阶最大值原先和现在均约 37.3 mm，超过足端球体半径 22 mm。相向的内部碰撞面已移开，当前证据不足以说明台阶触地刚度符合实物。

### 高度场与入口滑移

录像第 2、3 段分别是立即起步的连续起伏和等 0.60 秒的碎块。原场景分别在 x = 1.40、2.14 m 附近停住，新场景都过了 3.20 m 终点。两类高度场的最大压入分别由 25.1、30.4 mm 降至 13.0、12.9 mm。机身最大上行速度从 0.400、0.441 m/s 降至 0.370、0.345 m/s。但最长四足无正法向力的时间由 12、24 ms 增至 24、28 ms，碎块上 20 ms 内最大向上速度增量由 0.373 增至 0.490 m/s。没有观察到持续弹跳或跌倒，瞬时冲击并非处处更小。

对法向力 ≥10 N 且单位法向朝上分量 ≥0.5 的地形接触，取求解器接触点切向速度的模，包含足球自转。同一足同一步多点按法向力加权。只在两边都走完的 5 条连续起伏、2 条碎块上比较，每条的支撑平均切速取中位数，分别从 0.202、0.234 降至 0.153、0.159 m/s。

录像第 4 段用四分之一速度放大例外。等 0.60 秒后以 1.00 m/s 进入连续起伏，1.348 秒起左前足切向速度连续 94 ms 超过 0.50 m/s，积分 94.5 mm。在 0.94–2.14 秒近景内，左前足滑移路径由 72 增至 135 mm，左后足由 120 降至 60 mm。该条整程四足路径之和由 853 降至 620 mm。这里量的是接触点相对地面滑动的路径长度，不等于球心位移。整体减少和局部拖脚同时存在。

[入口复核](https://github.com/Mtrya/go2-stride/issues/656#issuecomment-7657067082)另测只改[四个显式碰撞对](https://mujoco.readthedocs.io/en/stable/XMLreference.html#contact-pair)的方案，保持平地接近段为 20 ms。先把碰撞对也设为 20 ms，16 条逐条重现原成败和对顶步数，轨迹存在浮点差异。[另测全场 10 ms](https://github.com/Mtrya/go2-stride/issues/656#issuecomment-7657106009)。三种缩短时间常数的方案都完成 16 条高度场路线且无对顶。

| 高度场设置 | 最大压入 | 最长连续快速滑移 | 单次快速滑移最长路径 | 机身最大上行速度 |
| --- | ---: | ---: | ---: | ---: |
| 全场 5 ms | 13.0 mm | 94 ms | 104 mm | 0.370 m/s |
| 只改足与高度场的碰撞对为 5 ms | 13.5 mm | 150 ms | 133 mm | 0.653 m/s |
| 全场 10 ms | 20.1 mm | 92 ms | 115 mm | 0.497 m/s |

每列分别在 16 条路线中取最大值。快速滑移按同一只脚连续超过 0.50 m/s 计算。全场 5 ms 的最大压入、最长路径和上行速度峰值更小，因此保留该设置。这个取舍只用于演示。

## 复跑与适用范围

```sh
uv run --locked go2-demo --terrain stairs
uv run --locked go2-demo --terrain rough
uv run --locked go2-demo --terrain rubble
uv run --locked go2-demo --terrain stairs --original-contacts
```

新录制保存场景选择。`--original-contacts` 恢复分离台阶和 20 ms 接触，`--continuous-stair-top` 可重建只合并最高踏面与平台的几何。用空缓存重放两类旧记录，24 条原始指令和 [#646](https://github.com/Mtrya/go2-stride/pull/646) 的真实按键录制共 50 份 CSV 与旧版逐字节相同。开发、预留及下台阶的 23 份正式场景共 506 个文件的 SHA-256 也完全一致。预留场景只核对文件，没有拿来选演示参数。

两组都从 `go2-demo` 入口跑完六种地形，各 150 个控制步。新演示又在 Xvfb 隔离窗口用 W 键直行后松开，台阶、连续起伏和碎块各完成一次。三个窗口的 1,452 个实录控制步与离线回放逐帧核对，三条均到达终点、无跌倒、无对顶。按键为程序注入，手柄操作仍需另行现场确认。

下载上方归档，在[对应源码](https://github.com/Mtrya/go2-stride/tree/b20a80b7c2cea42d5de22424b49f20d3b0b60db0)根目录执行。脚本从原版配方和当前默认配方独立生成场景，用实际回放入口输出轨迹，再逐物理步核对和重建录像。

```sh
echo "edc2fb8e616c38a9791a8980a0b37b57b2837ce87578e935b804b9c396fd6c13  go2-demo-contact.tar.gz" | sha256sum -c -
tar -xzf go2-demo-contact.tar.gz
bash demo-contact/scripts/reproduce.sh demo-contact recheck
```

先看 `comparison.json` 的 `stairs.trials` 和 `groups`，再按 `runs` 中的名称到 `original/physics`、`demo/physics` 查每个 2 ms 的 NPZ 数据。`pairs-20`、`pairs-5`、`feet-10` 是三个接触对照。`live` 保存实际窗口录制。精确复核依赖同平台浮点、字体和视频编码环境。

这些结果支持在 [#617](https://github.com/Mtrya/go2-stride/issues/617) 中把演示夹足与策略能力分开判断。没有检验全部布局、真实材料或其他权重在新场景下的鲁棒性。正式基准保持原模型，后续策略仍按原场景独立评估。
