# 运行手册 · 本地与 CI

[项目总纲](../README.md) · [首次部署与排障](../docs/setup.md) · [实验报告模板](../docs/report.md)

## 三层入口

| 层 | 文件 | 职责 |
| --- | --- | --- |
| 宿主 | [verify.ps1](verify.ps1) / [verify.sh](verify.sh) | 预检、创建输出目录、构建单个服务、失败时返回非零状态 |
| 容器 | [compose.yaml](../compose.yaml) · [CPU](../docker/Dockerfile.cpu) · [GPU](../docker/Dockerfile.gpu) | 选择镜像、GPU 和挂载。镜像的构建上下文仅为 docker 目录 |
| 任务 | [lab.sh](lab.sh) · [check_env.py](check_env.py) | 容器内部的命令分发、矩阵乘和 Profiler 校验。不要在宿主直接执行 |

Windows 首次用 `.\scripts\verify.ps1 -Device gpu`，Bash 首次用 `bash scripts/verify.sh gpu`。只检查时分别追加 `-CheckOnly` 和 `--check-only`。CPU 对照把 gpu 改为 cpu。两条路线互相独立。

## 日常命令

以下命令在仓库根目录执行，PowerShell 与 Bash 相同。先构建所选服务。只验收 GPU 时也能用 gpu 服务运行 layout，寻址例子本身使用 CPU。

| 目的 | 命令 |
| --- | --- |
| 环境自检 | `docker compose run --rm gpu check` |
| 自检、单测和短训练 | `docker compose run --rm gpu verify` |
| 单独回归 | `docker compose run --rm cpu test` |
| 验证转置与共享存储 | `docker compose run --rm gpu layout` |
| 第一课快速检查 | `docker compose run --rm gpu benchmark --steps 10 --pairs 3` |
| 第一课正式计时及额外采样 | `docker compose run --rm gpu benchmark --output runs/b128-01.json --trace` |
| 组合实验 | `docker compose run --rm gpu ablation --output runs/ab-01.json --trace-dir traces/ab-01` |
| 第二课参考测试 | `docker compose run --rm gpu test -p "test_reference.py"` |
| 查看编译器 | `docker compose run --rm gpu toolchain` |
| 进入一次性 Bash 会话 | `docker compose run --rm gpu shell` |

旧版离线讲义中以 `python labs/` 开头的命令可在 `shell` 会话中执行，或使用本页的 Compose 命令。服务名决定实验设备，不再传 `--device`。结果文件和四组实验的 trace 目录不能重名。切换 CPU 对照时更改输出名。容器内 `/lab/labs`、`/lab/tests`、`/lab/scripts` 只读，编辑源文件请回宿主。结果写至 `/lab/runs`、`/lab/traces`，退出后保留。个人目录、Git 元数据与模型资产没有挂载。临时编译可使用容器可写的 /tmp。

修改 Python、测试和任务脚本后直接重跑。依赖变更写入相应 Dockerfile，重新 `docker compose build gpu` 或 `docker compose build cpu`。重建前后记录 `git rev-parse HEAD`、镜像版本、设备和驱动，做一次 verify。回退时从已知可用提交恢复对应配置并重建，不清理其他项目的容器和缓存。

## Linux CI 或自管服务器

在装有 Docker Engine、Compose 插件的独立检出目录运行。默认走 CPU。GPU 任务仅分派到具备可用 NVIDIA 运行时的专用 runner。

```bash
set -euo pipefail
export COMPOSE_PROJECT_NAME="infra-lab-${CI_JOB_ID:-$$}"
bash scripts/verify.sh cpu
```

GPU runner 运行 `bash scripts/verify.sh gpu`。使用非默认用户的原生 Linux 工作区，若后续直接使用 Compose，先在当前 Bash 会话运行 `export LAB_UID="$(id -u)" LAB_GID="$(id -g)"`。包装脚本在自身进程内会自动设置。多个任务并行时分开工作目录和输出文件名。脚本使用一次性容器，不启动守护服务、不发布端口。没有配置定时任务、自动推送或远程部署。

CI 以进程退出码判断通过。CPU 单测只能作为逻辑回归依据。性能对照应固定硬件和负载，避免共享 runner 上的噪声。留存脱敏的环境摘要和数据表，原始 trace 仅在受控环境中查看。
