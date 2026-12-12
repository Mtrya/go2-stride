# 连续起伏与碎块上的前视因果对照

[#601](https://github.com/Mtrya/go2-stride/issues/601) 复核前视策略进入真实崎岖地形时是否在触前调整足端，以及输入被遮蔽后能否走完同一路线。既有台阶和离散障碍对照使用同一份候选。本轮采用 Miki 等比较触前抬脚和全程通过的做法，并用单控制步配对隔离触前动作。 [台阶与离散障碍对照](perceptive-final-local-rerun.md) · [Miki 等，图 4](https://arxiv.org/abs/2201.08117)

## 方法与复跑

使用前视发布候选 0400（`c53474fdd13bc56afd36e20f6b30fe5ecad297211f38c44cbb17c449890634e2`）和已发布纯本体 v3（`5dae5c71fbeaa2b0a9726b68e4d0edb71b0e769cc283bf0eeb017c25c864b8da`）。在 Linux CPU、MuJoCo 4.1.0 下取开发种子 4919 的连续起伏和碎块直行子场景，最大高度参数 120 mm。先站 0.6 s，再发 0.9 m/s 直行指令 8 s，场内终点 x=3.20 m。真实前视和整程遮蔽使用同一权重。整程遮蔽用基座下方的地面读数填充网格，保留碰撞几何。

由真实前视回放中第一次接触高程场的时刻，向前 80 ms 后向下对齐到最近的 20 ms 控制步。重放相同前缀，核对关节和机身位置、速度、求解器热启动量以及上一动作完全相同。仅遮蔽其中一支在该控制步的前视输入，从下一步恢复。用独立 MuJoCo 数据缓冲计算两支控制步结束时的足端中心，比较两支更早首触前的帧。预先用 2 mm 区分本轮可解读的足端变化。 [前视发布权重](https://github.com/Mtrya/go2-stride/releases/tag/go2-570-local-rerun) · [纯本体发布权重](https://github.com/Mtrya/go2-stride/releases/tag/go2-556-proprio-v3)

```bash
git switch --detach 0dde5a003b3613f30be6ab42dd5d8f6fd1e647ba
fixture=/path/to/extracted-archive
PYTHONPATH=src:. uv run --locked python "$fixture/rough_preview.py" \
    /path/to/full/policy-0400.pt /path/to/policy-1600.pt /path/to/new-result
```

## 结果

| 场景 | 单步遮蔽起点 | 更早首触前最后一帧，真实前视相比单步遮蔽的左前足变化 | 首触，真实 / 单步遮蔽 |
| --- | ---: | --- | --- |
| 连续起伏 | 1.26 s | +16.6 mm 高度、+1.3 mm 前移 | 1.344 / 1.338 s |
| 碎块 | 1.24 s | +7.3 mm 高度、+4.7 mm 前移 | 1.330 / 1.324 s |

连续起伏共有 3 个干预后、首触前的对齐控制步，碎块有 4 个。干预当步归一化动作 L2 差分别为 0.372 和 0.222。两场景均由左前足首次接触高程场。真实前视的速度、机身和足端 CSV 与完整开发验收逐字节一致。

| 场景 | 真实前视 | 同权重整程遮蔽 | 纯本体 v3 |
| --- | --- | --- | --- |
| 连续起伏 | 4.56 s 到达 | 未到达，结束时 x=0.83 m | 4.70 s 到达 |
| 碎块 | 4.50 s 到达 | 4.40 s 到达 | 5.62 s 到达 |

六条回放都没有摔倒。连续起伏的整程遮蔽分支进入高程场后停在起段，纵向速度 RMSE 从 0.107 m/s 增至 0.808 m/s。碎块三组均通过。

## 结论

固定权重在两类地形首次接触前都使用了前视信息，左前足出现可测的抬高和位置调整。对连续起伏，完整前视使这份策略走出仅遮蔽分支卡住的地形起段。纯本体 v3 也通过，说明在这个固定场景有可用的本体控制策略。碎块上有触前动作差，但通过结果相同。单步干预确认了触前输入对动作的影响，整程遮蔽给出了路线差异。 [复核总帖 #492](https://github.com/Mtrya/go2-stride/issues/492) · [轨迹、摘要和复跑脚本](https://github.com/Mtrya/go2-stride/releases/download/go2-570-local-rerun/go2-rough-preview-causal.tar.gz)
