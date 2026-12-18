# 00 · 从 Windows 桌面端到第一次 GPU 验收

[项目总纲](../README.md) · [Codex 约定](../AGENTS.md) · [脚本与 CI](../scripts/README.md) · [下一步 · 图解](01-foundations.md)

**目标**　在同一个 Git 工作树中编辑课程、运行隔离的 Linux 容器、拿到能重复检查的结果。以 Windows 11 + NVIDIA + Docker Desktop（WSL2 后端）为主。已有 Linux Docker 环境可跳至第 2 步使用 Bash。没有 NVIDIA 设备时可独立完成 CPU 对照。

## 1. 先检查宿主，再决定是否需要安装

在 Windows PowerShell 中查看现有状态。下列命令不安装软件。

```powershell
git --version
wsl --status
wsl --list --verbose
nvidia-smi --query-gpu=name,driver_version --format=csv
docker version
docker compose version
docker info --format '{{.OSType}}'
```

| 层 | 通过条件 | 缺失时的处理 |
| --- | --- | --- |
| 版本控制 | Git 可用 | 先准备 Git 客户端 |
| WSL2 | Docker Desktop 使用 WSL 2 引擎 | 未安装时按 [Microsoft 指南](https://learn.microsoft.com/windows/wsl/install)配置。首次安装可由用户在管理员 PowerShell 运行 `wsl --install`，按提示重启。已有环境无须重复安装 |
| Windows GPU | GPU 型号和驱动可查 | CPU 路线可跳过。GPU 路线先排查 Windows 设备与驱动，容器不能修复宿主驱动 |
| Docker | Client、Server 都可访问，OSType 返回 linux，Compose v2 可用 | 安装或启动 [Docker Desktop](https://docs.docker.com/desktop/features/wsl/)，确认 Linux 容器与 WSL 2 后端。仅在 WSL 终端运行 Docker 时，给对应发行版打开 WSL Integration |
| 原生 Linux GPU | Docker 能申请 NVIDIA 设备 | 已在原生 Linux 上部署独立引擎时，按 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) 核对运行时。此步骤不适用于 Docker Desktop 的 WSL 集成 |

Windows 负责提供 [GPU 透传](https://docs.docker.com/desktop/features/gpu/)。遵循 [NVIDIA WSL 说明](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)，不要在 WSL 内安装 Linux 显卡驱动。Docker Desktop 路线也无需在发行版里再装一个 Docker Engine。项目的编译器、Python、PyTorch 和 CUDA Toolkit 都在镜像中。

## 2. 打开同一个仓库

从 GitHub 的 Code 菜单复制仓库地址，克隆一次即可。已有仓库直接进入根目录。桌面端 Codex 打开含有 `AGENTS.md`、`compose.yaml` 和 `README.md` 的这一层。PowerShell 与 WSL 不要分别维护两份进度。

```bash
git rev-parse --show-toplevel
git status --short --branch
git ls-files -- AGENTS.md compose.yaml
git log -1 --oneline
```

若看不到入口，核对分支和远端。工作树干净且当前在跟踪远端的 main 分支时可用 `git pull --ff-only`。有本地改动或分叉时先处理差异。目录名和盘符可自选。

## 3. 运行只读预检

二选一。预检检查 Docker 服务端、Linux 容器模式、Compose 配置，GPU 路线还检查宿主设备。不会拉取镜像、写入结果目录或运行训练。

**Windows PowerShell**

```powershell
.\scripts\verify.ps1 -Device gpu -CheckOnly
```

**WSL2 / Linux Bash**

```bash
bash scripts/verify.sh gpu --check-only
```

如果 Windows 执行策略限制 ps1，直接用第 1 步的只读命令和 `docker compose config --quiet`，然后按下节手动执行。不要降低系统执行策略。如果 WSL 里找不到 nvidia-smi，可在 Windows PowerShell 检查宿主并从该处启动 GPU 验收。

## 4. 构建和验收

选一条命令。第一次需要下载镜像。GPU 服务使用 [PyTorch 2.10.0 / CUDA 12.8 / cuDNN 9 devel](https://hub.docker.com/layers/pytorch/pytorch/2.10.0-cuda12.8-cudnn9-devel/images/sha256%3Ab574d4ccf6d8856a5d87dcadc667aa4f95dc18d337ef3a28d02b7b01897d7081)，固定 linux/amd64 摘要。基础镜像下载量约 9.5 GB，解压和构建缓存还需要额外空间。CPU 镜像只在需要 CPU 对照时构建。

| 运行平台 | GPU | CPU |
| --- | --- | --- |
| PowerShell | `.\scripts\verify.ps1 -Device gpu` | `.\scripts\verify.ps1 -Device cpu` |
| Bash | `bash scripts/verify.sh gpu` | `bash scripts/verify.sh cpu` |

脚本自动预检、创建输出目录、构建选定镜像并运行 `verify`。手动执行时，PowerShell 先用 `New-Item -ItemType Directory -Force -Path runs,traces`，Bash 先用 `mkdir -p runs traces`，然后从根目录执行下列命令。

```bash
docker compose config --quiet
docker compose build gpu
docker compose run --rm -T gpu verify
```

**验收标准**

1. 输出 Python、PyTorch 和 CUDA 构建版本，GPU 路线另有设备名与计算能力。宿主 nvidia-smi 中的 CUDA 版本、镜像 nvcc 版本、PyTorch 构建版本分别记录。
2. 成功写入临时文件，128 × 128 FP32 全一矩阵乘积每项等于 128。
3. 导出的 Profiler 数据有 CPU 算子轨道。GPU 路线还须包含实际 kernel 事件。此处自动清理临时 trace。
4. 单测通过，CPU 环境允许 CUDA 专项测试跳过。短训练执行一对、各三步并通过 loss 序列检查，最后出现 `PASS: cuda environment, tests and short training loop` 或对应的 cpu 提示。

环境验收不计为学习者完成实验。下一步做[张量寻址](01-foundations.md)并预测输出。正式计时与轨道留存见[第一课](../labs/01-profiling/README.md)。

## 5. 失败时按层定位

| 现象 | 下一项最小检查 |
| --- | --- |
| Docker 只有 Client 或引擎类型不对 | 检查 Docker Desktop 状态、`docker context show` 与 Linux 容器模式 |
| 拉取镜像失败 | 拆开运行 `docker compose build gpu`，核对网络、镜像源和磁盘容量。不要把代理凭据写入仓库 |
| 宿主有卡，容器申请 GPU 失败 | 检查 WSL2 后端与 Docker GPU 支持；原生 Linux 查 NVIDIA 运行时。不要直接判定驱动损坏 |
| 容器能看到 GPU，矩阵乘失败 | 保留首条错误，核对设备计算能力、PyTorch 构建和驱动兼容性。不要自动换用 CPU |
| 矩阵乘通过，Profiler 缺少 GPU 轨道 | 记录“计算通过，采集受阻”，检查 CUPTI 和平台采集支持。可运行无 trace 的短测试，仅报告计时 |
| 写目录失败或 Bash 报回车字符 | 从宿主先创建 runs、traces，检查挂载权限和 UID/GID。用 `git ls-files --eol scripts` 确认 sh 为 LF |
| 第二课找不到 nvcc 或 c++ | 运行 `docker compose run --rm gpu toolchain`，核对 devel 镜像。版本检查不代表扩展已成功编译 |

只分享已脱敏的环境摘要、失败步骤和首条相关错误。不要上传完整驱动进程列表、私人路径或原始 trace。
