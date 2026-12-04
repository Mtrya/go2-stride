# Windows 本机 CUDA 训练容量验证

[#140](https://github.com/Mtrya/go2-stride/issues/140) 回答本机 RTX 5060 Ti 8GB 能否运行 [#126](https://github.com/Mtrya/go2-stride/issues/126) 已定的 1,024 环境训练规模，并测量启动与更新开销。判据是从正常 Genesis 训练入口完成采样、PPO 更新和 checkpoint 保存，训练数值有限，生成的权重能进入现有 MuJoCo 六序列评分入口。本轮只验证运行条件，不以小预算的回放通过率判断配方是否学会行走。

此前复跑说明采用 Linux CUDA 环境。[Genesis 官方安装表](https://genesis-world.readthedocs.io/en/latest/user_guide/overview/installation.html#prerequisites) 也明确支持 Windows NVIDIA GPU 的仿真和无头运行；Linux CUDA 是其性能推荐，并非运行的必要条件。这改变了必须先获得 Linux GPU 资源的假设，促成本次实际入口验证。PyTorch 使用 [官方 CUDA 13.2 稳定索引](https://download.pytorch.org/whl/cu132/torch/) 中与锁文件同版本的 Windows Python 3.13 wheel。

## 配置与预算

2026-12-04 从干净提交 `1e8f8b1a2e0bbfa946b45fec3901395c3413a218` 运行。使用 [four-axis scaled 配方](../../configs/flat-ground-scaled-four-axis.toml)，SHA-256 为 `ad231234a1debba6c667662d0170918c7d57e64b3675074aef27f940405fa863`。种子 1，rollout 24 步；先运行 64 环境 × 2 次更新，再运行 1,024 环境 × 10 次更新，各自随机初始化、输出独立目录。不调整奖励、观测、网络或指令分布，不使用 held-out 地形，也不续入正式 200 次更新的实验。

配方保持每回合 12 s 指令，单轴纵向 ±0.50 m/s、单轴横向 ±0.25 m/s 和停步；动作幅度 0.50 rad，Actor/Critic 隐层 256/128/64，初始动作标准差 0.8，固定观测缩放、关闭在线归一化。它尚不包含正式三轴阶段的偏航和组合训练。[完整配方与六序列判据](scaled-flat-ppo.md)

| 运行条件 | 实际值 |
| --- | --- |
| 系统 | Windows 11，build 22631 |
| GPU / 驱动 | NVIDIA GeForce RTX 5060 Ti，8,151 MiB / 610.88 |
| Python | 3.13.18，Windows AMD64 |
| Genesis / MuJoCo | 1.5.0 / 4.1.0 |
| PyTorch / CUDA runtime | 2.15.0+cu132 / 13.2，计算能力 12.0 |
| CPU 线程 | Torch 4；OMP 1 |
| 模型 | Menagerie `79a68d43c43bf2a2b281495be4c0fe7759506db2` |

保留原项目 CPU `.venv` 和锁文件。CUDA wheel 安装在独立的 `work/cuda-torch`，训练子进程通过 `PYTHONPATH` 优先导入该 Torch 与固定提交的 `work/go2-gpu-runtime/src`。`worker.json` 记录实际模块路径；没有把当前编辑分支当作训练源码。开始训练前另做了 CUDA 矩阵计算，与 CPU 参考最大绝对差 `3.814697265625e-6`，该检查本身不替代 Genesis 验证。

## 复跑

[共享包 cuda-capacity-check.zip](https://github.com/Mtrya/go2-stride/releases/tag/windows-cuda-capacity-check) 包含 `probe.py`、`audit.py`、`run-01/`、`independent-check.json` 和 `cuda-availability.json`。`run-01/` 保留两次运行的配置、日志、监控、权重及六序列速度和四足轨迹。下载并解压后，从项目根目录在 PowerShell 运行；将 `$bundle` 改为解压目录，`$workspace` 选为新的工作目录。需要已可用的 uv、Git、NVIDIA 驱动及 `nvidia-smi`，首次获取依赖和固定 Menagerie 资产需要网络。输出目录必须尚不存在。

```powershell
$repo = (Get-Location).Path
$bundle = (Resolve-Path 'C:\path\to\cuda-capacity-check').Path
$workspace = Join-Path (Split-Path $repo -Parent) 'windows-cuda-check'
$overlay = Join-Path $workspace 'cuda-torch'
$runtime = Join-Path $workspace 'go2-gpu-runtime'
$output = Join-Path $workspace 'run-02'
$source = '1e8f8b1a2e0bbfa946b45fec3901395c3413a218'
New-Item -ItemType Directory -Path $workspace -Force | Out-Null

uv sync --locked --extra genesis --project $repo
if ($LASTEXITCODE -ne 0) { throw 'Dependency setup failed' }
$python = Join-Path $repo '.venv\Scripts\python.exe'
uv pip install --python $python --target $overlay --no-deps `
  --index-url https://download.pytorch.org/whl/cu132 'torch==2.15.0+cu132'
if ($LASTEXITCODE -ne 0) { throw 'CUDA Torch setup failed' }
git -C $repo worktree add --detach $runtime $source
if ($LASTEXITCODE -ne 0) { throw 'Pinned source checkout failed' }

$env:GO2_STRIDE_CACHE_DIR = Join-Path $workspace 'go2-cache'
$env:GS_CACHE_FILE_PATH = Join-Path $workspace 'genesis-cache'
$env:QD_OFFLINE_CACHE_FILE_PATH = Join-Path $workspace 'quadrants-cache'
$env:NUMBA_CACHE_DIR = Join-Path $workspace 'numba-cache'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
& $python -B (Join-Path $bundle 'probe.py') --repo $runtime `
  --python $python --cuda-torch $overlay --output $output --score
if ($LASTEXITCODE -ne 0) { throw 'Read the probe output and per-stage stdout.log' }
& $python -B (Join-Path $bundle 'audit.py') $output
if ($LASTEXITCODE -ne 0) { throw 'Artifact audit failed' }
```

控制器依次调用正常 `go2_stride.genesis.train` 模块，覆盖参数为 `--device cuda --num-envs 64 --rollout-steps 24 --iterations 2` 和 `--num-envs 1024 --iterations 10`，每次传入固定配方与独立 `--output`。训练后调用 `tools/run_scaled_flat_ppo.py` 原有的 `score(..., "four", False)`，对 `policy-0010.pt` 运行六序列评分，不渲染视频。此命令不会启动正式 200/300 次更新。无需为这些无视频运行设置 Linux 专用的 `MUJOCO_GL=egl`。

## 结果

两次训练均退出 0，并写出可加载 checkpoint。独立核对每行训练日志的全部数值字段均有限，包括损失、KL、熵、学习率、回报、跟踪误差及命令计数。

| 环境 × 更新 | 转移数 | 日志内训练循环 | worker 墙钟 | 训练 fall/数值终止计数 | 全局显存基线 / 采样峰值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 × 2 | 3,072 | 2.7931 s | 56.2405 s | 0 | 6,578 / 7,267 MiB |
| 1,024 × 10 | 245,760 | 11.4873 s | 30.9503 s | 70 | 6,581 / 7,479 MiB |

worker 墙钟包括模块导入、场景构建/JIT、训练、checkpoint 写入和退出；不能把它与训练循环之差全部归为 JIT。外层监控器墙钟分别为 59.1846 s 和 34.2194 s，还包含进程启动与监控轮询。第二次运行在第一次之后，缓存状态和环境规模同时不同，这两次耗时不是规模加速比的对照。

1,024 环境日志中，第 4→5 至第 9→10 次更新的六个相邻时间差中位数为 **1.08458 s/update**。把 10 次循环时间线性放大 20 倍约为 229.7 s，再加本次循环外约 19.5 s 开销约为 249.2 s。因此可用“约 4 min 训练进程”安排 200 更新的下一轮预算；这是一次短跑的估算，不包含 MuJoCo 评估与录像，也不保证更长运行的耗时。

显存以 1 s 间隔调用 `nvidia-smi` 采样，基线 6,581 MiB 与峰值 7,479 MiB 都包含桌面和其它程序，不能解释为训练独占占用；采样也可能漏掉瞬时峰值。1,024 环境的最小采样剩余显存为 414 MiB，说明本次能运行，并不证明其它应用负载下仍有相同余量。Torch 峰值 allocated 为 69.78 MiB，reserved 为 102 MiB；该分配器统计不涵盖 Genesis/Quadrants 等其它 CUDA 分配。

第 10 次权重 SHA-256 为 `793eabdfbb5213826d1aaecf5dbf2e96a483cc97fa1f44fe8247259f4a568adf`。MuJoCo 六序列 **0/6 通过**；前后左右四条均完成 400/400 控制步，重新起步和换向两条均完成 750/750 步，全部数值有限且无摔倒。固定运动段后半的目标轴速度中位数分别为前进 `+0.000488`、后退 `−0.000467`、左移 `+0.002931`、右移 `−0.000049` m/s，四条的每足完整摆动计数均为零。训练中的 70 次结束计数与这六条确定性回放无摔倒是不同产物，不能相互替代。

独立从原始 CSV 核对了四足逐帧数量、20 ms 时间对齐和全部数值有限性；重新计算的三轴 RMSE 与摘要差低于 `1e-12`。这些数据证明 checkpoint→MuJoCo→速度/足端→评分链路可用，同时明确这份 10 更新权重尚未学会四向运动；没有用无摔倒或训练回报替代步态判断。

## 结论与下一步

在上述版本、配方、驱动和当前桌面负载下，本机 Windows GPU 已实际完成 1,024 环境训练入口，解除“需要先等待 Linux GPU 才能开始验证”的运行条件阻塞。下一步可在 [#126](https://github.com/Mtrya/go2-stride/issues/126) 原负责人协调下，保留既定配方执行正式预算，并继续用六序列和两端回放判断是否学会运动。该容量预试验不替代正式训练，不改变 [#133](https://github.com/Mtrya/go2-stride/issues/133) 的在途工作。

本轮没有提供相同预算、相同软件栈的 CPU/GPU 或 Windows/Linux 配对训练，因此不能把与历史策略的任何行为差异归为 GPU 单一原因，也不能据此承诺跨平台轨迹相同。正式 200 更新及三轴阶段能否建立自然步态，仍需对应权重、速度、逐足轨迹和录像回答。
