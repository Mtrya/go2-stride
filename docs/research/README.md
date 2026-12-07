# Go2 Stride 调研归档

按研究问题将笔记放入 `docs/research/<field>/`。使用简短的英文小写目录名，多个词以连字符连接。相关主题优先归入现有领域。配置、实测轨迹、录像和运行结论见 [实验记录](../experiments/)。

| 领域 | 笔记 |
| --- | --- |
| 课程与指令采样 | [复杂地形课程与指令分布](curriculum/terrain-and-command-curricula.md) |
| 奖励和仿真迁移 | [奖励与迁移审查](rewards-sim2sim/reward-and-transfer-review.md)、[台阶后足净空奖励](rewards-sim2sim/stair-hind-foot-clearance-reward.md) |
| 流式控制 | [状态与优化审查](streaming-control/state-and-optimization-review.md) |
| 感知步态 | [前视高度输入与融合](perceptive-locomotion/forward-height-and-fusion.md)、[高程网格、编码融合与高障碍越障奖励设计](perceptive-locomotion/grid-encoder-and-obstacle-rewards.md) |

阅读笔记应记录原文与相关章节或作者实现、核心方法和实验设置、适用边界，以及它改变了 Go2 Stride 的哪项假设、对照或实现选择。关联 GitHub 工单，并和对应实验记录互相链接。

原文优先链接到作者、出版方或官方预印本。轻量且可再分发的原文可随笔记入库，注明来源、版本与许可证。体积较大的可再分发附件可按仓库共享规则放入 GitHub Release，并在笔记内链接。材料的再分发许可不明确时保存官方链接。
