# 环境准备

[首页](../README.md) · [实验 01](../labs/01-profiling/README.md)

从仓库根目录开始。选一个环境，后续安装和执行都用同一个 Python 解释器。没有 GPU 时，CPU 版可完成训练流程、计时练习和算子参考测试。

## 1. 创建隔离环境

**Linux / WSL2 / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

若 PowerShell 限制执行激活脚本，可将后续命令中的 `python` 换为 `.\.venv\Scripts\python.exe`。如果准备写 CUDA 扩展，也可以直接从 [WSL2 + NVIDIA](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) 开始。Windows 与 WSL2 各自创建环境，不共用虚拟环境目录。

## 2. 安装 PyTorch

在 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/) 选择系统、Pip、Python 和计算平台。按页面给出的命令安装，使用当前环境的 `python -m pip`。实验 01 只导入 torch，无需模型、数据集或 CUDA 编译器。

```bash
python -c "import sys, torch; print(sys.version, torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python labs/01-profiling/benchmark.py --device cpu --steps 3 --pairs 1
```

第一行依次显示 Python、PyTorch、PyTorch 构建所用的 CUDA 版本以及当前能否使用 CUDA。CPU 构建中后两项通常是 `None False`。

## 3. 验证 NVIDIA GPU 路径

```bash
nvidia-smi
python -c "import torch; x=torch.randn(128,128,device='cuda'); print(torch.cuda.get_device_name(0), (x@x).shape); torch.cuda.synchronize()"
python labs/01-profiling/benchmark.py --device cuda --steps 3 --pairs 1
```

矩阵乘应得到 `torch.Size([128, 128])`。显式指定 cuda 时，设备不可用会退出，防止把 CPU 数据填进 GPU 报告。

| 现象 | 先查什么 |
| --- | --- |
| 找不到 torch | 用 `python -m pip show torch` 和 `python -c "import sys;print(sys.executable)"` 核对解释器 |
| 驱动可见，torch.version.cuda 为 None | 确认选了 CUDA 构建并装到了当前环境 |
| CUDA 构建存在，运算失败 | 保留首条错误和版本，分别查驱动兼容性、设备可见性、架构支持 |
| 运算成功，编译扩展找不到 nvcc | 进入实验 02 时单独检查 CUDA Toolkit 和主机 C++ 编译器 |

分享结果时只保留必要的版本和设备信息，删除账号、绝对路径、进程列表与设备标识。原始日志留在本地。
