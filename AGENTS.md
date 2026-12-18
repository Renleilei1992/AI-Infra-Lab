# AI Infra Lab · Codex 工作约定

本仓库以可复现的实验学习 AI 系统工程。帮助学习者形成自己的诊断判断，区分代码阅读、实际测量、模拟和假设。

## 新会话怎样接手

1. 在仓库根目录确认 `git status --short --branch` 和 `git log -3 --oneline`，识别本地改动和当前分支。保留用户工作，不自动重置或强推。
2. 读 [项目总纲](README.md) 与 [阶段路线](docs/roadmap.md) 的相关条目。处理个人学习任务时，再读 [学习看板](personal/README.md)。若存在 `personal/local/handoff.md`，仅在本机接续任务时读取，按最新实测证据处理冲突。
3. 环境任务先看 [搭建顺序](docs/setup.md) 与 [脚本手册](scripts/README.md)。实验任务看对应的 `labs/NN-topic/README.md` 和测试。只读相关内容，避免全仓库扫描原始 trace 或模型文件。
4. “继续学习”时简述当前阶段、已有证据和本次最小验收目标。首次环境任务只做到环境验收。学习时先给一个可验证的问题，让学习者有机会预测结果，再解释原因。用户明确要求直接实现时照做。

## Windows / WSL2 与 Docker

- Windows 桌面端管理 Git、编辑和编排。Python、PyTorch、CUDA 编译、训练、测试和性能分析均通过 Linux 容器执行。宿主只运行 Git、Docker、PowerShell / Bash 和只读环境探测。
- 不在 Windows 或 WSL 宿主安装项目 Python 依赖，不写系统环境变量，不修改执行策略、NVIDIA 驱动或系统级配置。缺少宿主能力时指出具体阻塞和对应的手动步骤。不要自行安装第二套 Docker Engine。
- 依赖变更写入 `docker/Dockerfile.cpu` 或 `docker/Dockerfile.gpu`，固定版本并重建对应镜像。临时容器内的修改不会保留。跨平台脚本保持 LF，源码通过只读挂载进入容器。
- PowerShell 预检用 `.\scripts\verify.ps1 -Device gpu -CheckOnly`，完整验收去掉 `-CheckOnly`。Bash 用 `bash scripts/verify.sh gpu --check-only`，完整验收去掉 `--check-only`。预检不构建镜像。CPU 对照可显式改选 cpu。
- 日常使用 `docker compose run --rm cpu test`、`docker compose run --rm gpu check`。GPU 验收必须有 CUDA 矩阵乘与 GPU 轨道。缺少 Docker 或 GPU 时如实说明覆盖范围，禁止把 CPU 数据写成 CUDA 结果。

## 实验与验证

- 优先使用 Python / PyTorch 参考实现与 C++ / CUDA 候选接口。先锁定输入、设备、精度、布局和容差，覆盖边界、错误输入与回退路径。只实现前向的算子不得直接替换训练路径。
- 性能优化提供可复现基准，记录改动前后原始轮次、中位数、波动、预热、计时边界、正确性和负例。区分 Agent 耗时、程序端到端时延与内核时间。不要把公开 PR 的结果当成本机收益。
- 改动代码后运行相关测试和示例，至少覆盖 CPU 测试，涉及 CUDA 时补 GPU 测试。改动部署时检查 `docker compose config --quiet`、脚本失败路径和对应服务验收。报告未跑项目。新增课程同步首页、路线与相对链接。

## 信息边界与交接

- 公共教材、测试、脚本和提交说明保持通用。身份、单位、内部项目、凭据和原始日志不进 Git。个人方向、预算、脱敏进度仅放在 `personal/`，此目录仍公开。保留现有许可证署名。
- 本地草稿和可选交接记录保存在被忽略的 `personal/local/`，原始结果进 `runs/` 与 `traces/`。不提交模型、数据集、缓存、编译产物或未经清理的系统信息。只暂存相关文件，检查 `git diff --cached --check` 和变更范围。
- 实验结束后记录代码版本、命令、证据位置、已验证和未验证项、一个待解决问题。个人进度只按明确反馈或可归属的学习成果更新。助手自检不自动晋级，无新证据不写空复盘，重大方向变化先讨论。
