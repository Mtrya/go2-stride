# 开发台阶踏面与障碍布局变化

[#337](https://github.com/Mtrya/go2-stride/issues/337) 用 [#332 的冻结候选](https://github.com/Mtrya/go2-stride/releases/tag/lateral-anchor-main-candidate-l4) 分别改变台阶踏面、障碍布置种子与间距。沿用开发最高级 45 mm 台阶、上限 55 mm 障碍和现有常规命令生成规则。后者按路线长度确定 +0.34 m/s 直行段，接着给两段组合与停步。几何因子的分离参考 [Miki 等附录 S4](https://arxiv.org/html/2201.08117#S4)。

| 场景 | 踏面或障碍间距 | 通过 |
| --- | --- | --- |
| 45 mm 台阶，种子 103 | 0.20／0.24／0.28 m | 通过／通过／通过 |
| 55 mm 障碍，种子 103 | 0.41／0.45／0.51 m | 通过／通过／未通过 |
| 55 mm 障碍，种子 151 | 0.41／0.45／0.51 m | 通过／通过／通过 |
| 55 mm 障碍，种子 271 | 0.41／0.45／0.51 m | 未通过／未通过／未通过 |

全部 12 条回放存活并停稳。种子 271 的三个障碍间距在切到组合命令时，距机身终点还差 0.336／0.530／0.613 m，其中 0.45 m 工况先出侧界。相同间距的种子 151 均通过，最慢一条在 9.66 s 四足清障。最长间距使种子 103 从通过变为未清障。既有开发台阶和障碍的对照轨迹与独立开发复跑逐字节一致。

这次样本中，间距和障碍布局都影响通过，跨间距重复的布局差异更大。优先比较每级一种布局与每级多布局训练，并沿用同一独立筛选。 [对照 #338](https://github.com/Mtrya/go2-stride/issues/338)

[发布包](https://github.com/Mtrya/go2-stride/releases/tag/development-geometry-robustness-cpu)包含每趟配置、路线、足端／机身轨迹和复算。用发布指定的固定源码及锁定依赖，解压 `geometry-reproduction.tar.gz` 到 `evidence` 目录，从源码根目录运行：

```sh
export PYTHONPATH="$PWD/src:$PWD/tools:$evidence"
.venv/bin/python "$evidence/layout_geometry.py" /path/to/policy-0030.pt development-geometry
```
