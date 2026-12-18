# AI Infra Lab

**为什么训练时只多读了一个数字，整段程序就可能变慢？**

从这个问题出发，沿着一次计算经过的路径学习 AI 基础设施。先看 Python 何时等待 GPU，接着用 C++ / CUDA 写一个算子，再把它放回系统，检查正确性、延迟与回退行为。

适合有编程经验、刚接触深度学习系统的读者。首课使用合成数据。Windows 桌面端负责编辑和编排，项目依赖与实验放在 Linux 容器中。

## 项目总纲

| 顺序 | 入口 | 这一步做什么 |
| --- | --- | --- |
| 搭建 | [Windows / WSL2 / Linux 部署](docs/setup.md) | 预检宿主，选 CPU 或 GPU 服务，跑通环境验收 |
| 理解 | [图解导学](docs/01-foundations.md) | 手算张量地址，区分 CPU 提交与 GPU 完成 |
| 实践 | [八阶段学习路线](docs/roadmap.md) | 每次完成一个有验收条件的实验 |
| 诊断 | [NVIDIA 案例与 Agent Skill](docs/cases/nvidia/README.md) | 用真实 PR 和四组对照验证性能解释 |
| 复盘 | [实验记录模板](docs/report.md) | 留下环境、数据、反例和回退条件 |

**开发入口**　[AGENTS.md](AGENTS.md) 约定 Codex 如何接手与验证。[脚本手册](scripts/README.md) 汇总常用命令和 CI 用法。

## 第一次运行

在 Codex 桌面端打开本仓库根目录。先按[部署指南](docs/setup.md)核对 Git、WSL2 与 Docker Desktop。Windows PowerShell 先运行预检，再执行完整验收。第二条会下载并构建较大的 GPU 镜像。

```powershell
.\scripts\verify.ps1 -Device gpu -CheckOnly
.\scripts\verify.ps1 -Device gpu
```

Bash 使用 `bash scripts/verify.sh gpu --check-only` 和 `bash scripts/verify.sh gpu`。无 NVIDIA GPU 时把服务改为 cpu。验收完成后，运行 `docker compose run --rm gpu layout`，再尝试[第一课](labs/01-profiling/README.md)的两种 loss 读取策略。

**给桌面端 Codex 的第一条消息**

> 阅读根目录 AGENTS.md 和部署指南，确认当前分支和工作区状态。先只做宿主与 Compose 预检，列出已具备的条件、阻塞点和下一条命令。不要修改宿主配置或开始正式实验。

## 从哪里继续

| 学习阶段 | 想弄清的问题 | 可交付的成果 |
| --- | --- | --- |
| [训练与计时](labs/01-profiling/README.md) | 时间花在计算、等待还是日志上？ | 两组计时、时间线和一个反例 |
| [算子与访存](labs/02-bias-relu/README.md) | 少写一次中间结果能省多少时间？ | 参考实现、边界测试和自写 kernel |
| 03–04 · 框架与分布式 | 什么时候启用加速？显存省在哪里？ | 回退测试、显存账本和故障复盘 |
| 05–06 · 推理与服务 | 单次生成快，排队后还快吗？ | 首 token 延迟、吞吐和排队曲线 |
| 07–08 · 回归与交付 | 怎样让别人复现问题并验证修复？ | 最小复现、一页报告和演示 |

目前 **01 可运行，02 提供参考实现和测试，03–08 提供任务与验收标准**。按[路线](docs/roadmap.md)逐步推进，完成一个实验再加一个变量。已构建 CPU 服务时可先运行 `docker compose run --rm cpu test`。

## 如何贡献

欢迎提交复现实验、失败样本或文档修正。请附环境、最小命令、预期与实际结果。性能结论要给出正确性检查、重复测量和适用范围。请清理本机路径、敏感日志和第三方数据。

[MIT License](LICENSE)
