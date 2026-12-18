# NVIDIA GPU 排障案例 · 从 Skill 追到代码

[学习路线](../../roadmap.md) · [第一阶段图解](../../01-foundations.md) · [四组对照与测量记录](ablation.md)

**第一次只读案例一。** 先问自己，调用 `.item()` 一定在等显卡吗？读完上游代码，再用本仓库的四组实验回答。其余案例分别留给算子接入和显存排查。

这里的 Skill 是给智能体使用的任务说明，写清何时介入、需要哪些证据、下一步怎样选、什么情况下停止。案例库提供过去的解决办法，执行效果仍要在当前硬件和负载上验证。下文按 2026-12-18 查阅的版本整理，外部源码链接固定到对应提交。**已合并的 PR 能证明上游改了什么。仅凭 PR 和案例条目，无法确定作者使用了哪种 Agent，也无法得出本机加速比。**

## 先判断要用哪种 Skill

```mermaid
flowchart TD
  A["报告变慢或运行失败"] --> B{"设备可见且基础运算通过？"}
  B -->|否| C["核对环境与设备分配"]
  B -->|是| D{"结果正确且稳定？"}
  D -->|否| E["缩小失败输入，检查访存和同步"]
  D -->|是| F["固定负载，采集系统时间线"]
  F --> G{"最值得验证的信号"}
  G -->|主机忙或设备空档| H["案例一 · 重复计数与等待"]
  G -->|多个小内核与临时复制| I["案例二 · 融合与布局"]
  G -->|容量受限| J["案例三 · 张量生命周期"]
  H --> K["对照原实现，记录正确性、时延和回退条件"]
  I --> K
  J --> K
```

| 场景 | 打开上游原文 | 值得借鉴的做法 | 不能直接套用的前提 |
| --- | --- | --- | --- |
| 有性能投诉，原因不明 | TensorRT-LLM [分析](https://github.com/NVIDIA/TensorRT-LLM/blob/78ac47966c9ca7de0836223573b59d99ef31001f/.claude/skills/perf-analysis/SKILL.md) → [案例库](https://github.com/NVIDIA/TensorRT-LLM/blob/78ac47966c9ca7de0836223573b59d99ef31001f/.claude/skills/perf-optimization-casebook/SKILL.md) → [优化](https://github.com/NVIDIA/TensorRT-LLM/blob/78ac47966c9ca7de0836223573b59d99ef31001f/.claude/skills/perf-optimization/SKILL.md) | 先确定指标与瓶颈，查相似条件，再挑干预措施。优化失败也可以作为反例保存 | 原工程的角色、工具和构建环境不随单个文件迁移 |
| GPU 间歇空闲 | [Nsight Systems](https://github.com/NVIDIA/nsight/blob/9c0d81627ef7104d5dc6d4a1362d7472e463b64c/skills/nsight-systems/SKILL.md)、[主机优化](https://github.com/NVIDIA/TensorRT-LLM/blob/78ac47966c9ca7de0836223573b59d99ef31001f/.claude/skills/perf-host-optimization/SKILL.md) | 从线程、CUDA API、GPU stream 时间对应关系追查提交是否迟到 | 空档也可能来自输入、通信或等待其他流 |
| CUDA 结果偶发错误 | [Compute Sanitizer](https://github.com/NVIDIA/nsight/blob/9c0d81627ef7104d5dc6d4a1362d7472e463b64c/skills/compute-sanitizer-diagnose-cuda-bugs/SKILL.md) | 先复现错误，按越界、未初始化读、共享内存竞争、屏障使用等症状选检查 | 检查时的运行时间不可充当性能基线 |
| 已锁定单个热点内核 | MIT HAN Lab [NCU Report](https://github.com/mit-han-lab/ncu-report-skill/blob/c7980a43cb88a8734d113b22b57ff66746cf5719/SKILL.md) | 用 Nsight Compute 检查内存访问、资源占用和停顿，寻找能被实验推翻的解释 | 该项目重点覆盖 B200/B300，架构特性、阈值和工具版本需重查 |
| 节点突然看不到卡 | NVIDIA DeepOps [驱动诊断](https://github.com/NVIDIA/deepops/blob/a70b62b951e51900e78e213ab257217db08adbab/skills/diagnose-driver-install/SKILL.md) | 分清作业是否获配设备、硬件是否可见、驱动模块是否可用 | 面向 DeepOps 管理的 Linux 节点。不要在桌面或 WSL2 执行它的运维修复流程 |

**迁移前记下环境。** 设备名、计算能力、驱动、框架与 CUDA 构建、是否处于容器或 WSL、输入形状和精度、是否有图捕获及多卡通信。按 [NVIDIA 设备表](https://developer.nvidia.com/cuda/gpus) 核对计算能力。同属 Blackwell 的 GeForce RTX 50 系列与 B200 也存在差别。[WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)明确说明 WSL 使用 Windows 主机驱动。设备不可见时先做只读核对。

## 案例一 · 每层都在重新计算同一个数

**来源**　[案例条目](https://github.com/NVIDIA/TensorRT-LLM/blob/78ac47966c9ca7de0836223573b59d99ef31001f/.claude/skills/perf-optimization-casebook/references/runtime-execution/move-bookkeeping-into-cpp-op.md) · [已合并 PR #12631](https://github.com/NVIDIA/TensorRT-LLM/pull/12631) · [主机侧元数据](https://github.com/NVIDIA/TensorRT-LLM/blob/ae84aaddb6f18ba0430f42dd6b6bf5ee8dfc7e55/tensorrt_llm/_torch/auto_deploy/custom_ops/attention/trtllm_attention.py#L109-L180) · [C++ 接口](https://github.com/NVIDIA/TensorRT-LLM/blob/ae84aaddb6f18ba0430f42dd6b6bf5ee8dfc7e55/cpp/tensorrt_llm/thop/IndexerKCacheScatterOp.cpp) · [缓存写入测试](https://github.com/NVIDIA/TensorRT-LLM/blob/ae84aaddb6f18ba0430f42dd6b6bf5ee8dfc7e55/tests/unittest/_torch/attention/sparse/test_dsa_indexer.py#L660)

**场景**　推理一次前向要经过很多层。每层都要知道这一批有多少上下文请求、共有多少上下文 token。即使每次只花几微秒，同样的归约、切片和跨语言调用重复几十次，也可能拖慢下一次提交。小批量、设备计算时间短时尤其值得排查。

**先读两处。** 在 PR 的 Files changed 中搜索 `_parse_request_types` 和 `num_ctx_tokens`，找到旧路径的重复求和。再看上述主机侧元数据源码，检查 `host_request_types` 和 `host_context_lengths` 是在哪里分配的。

<details>
<summary>为什么不能见到 item 就说 GPU 在等？</summary>

在这里核对的 AutoDeploy 路径中，这两个缓冲区明确创建在 CPU 上。对 CPU 数据做 sum 和标量提取有主机开销，不能由此断定有设备到主机的同步。即使使用了锁页主机内存，它仍是主机内存。若源数据本来来自异步拷贝，还要向上追溯哪一步保证了数据就绪。

[PyTorch 的同步提示](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html#avoid-unnecessary-cpu-gpu-synchronization)针对 CUDA 张量。拿到可在 Python 中使用的值之前，尚未完成的设备工作可能需要等待。应当核对实际设备、拷贝方向、同步调用和下一次提交的位置。上游案例条目提到同步，读源码可以进一步限定这条解释的适用范围。

</details>

**上游改动**　将本次前向不变的计数放到准备阶段计算后传入注意力算子。另一项独立改动是把张量视图与缓存写入前的部分格式处理收进 C++ 接口。两者同在一个 PR，整体收益不能简单归因于其中一项。下面的实验只模拟计数外提，另加日志读回作为独立变量，没有实现上游缓存算子。

**验证与回退**　让两批输入长度交替，刻意覆盖纯上下文、纯生成和混合批。对照请求数、token 数、缓存写入和输出。若旧计数泄漏到下一步，立即恢复按需计算。若 GPU 始终有工作可做，主机提速未必改变端到端吞吐。

**面试追问**　把逻辑挪到 C++ 就会快吗？先比较一次前向的调用次数，再分开验证减少重复工作与缩短语言边界开销。若绑定层仍然反复返回 Python 标量，单换实现语言没有消除依赖。

[动手做四组实验](ablation.md) · [示例 Skill A](host-counts/SKILL.md) · [示例 Skill B](scalar-readback/SKILL.md)

## 案例二 · 拼接完马上量化，中间张量能省吗？

**来源**　[案例条目](https://github.com/NVIDIA/TensorRT-LLM/blob/78ac47966c9ca7de0836223573b59d99ef31001f/.claude/skills/perf-optimization-casebook/references/kernel-and-fusion/fuse-datamovement-into-quantize.md) · [已合并 PR #11899](https://github.com/NVIDIA/TensorRT-LLM/pull/11899) · [绑定检查](https://github.com/NVIDIA/TensorRT-LLM/blob/9a070ed709f3e8008a24efdc3dbbfc852b1bfc9a/cpp/tensorrt_llm/thop/fusedCatFp8Op.cpp#L29-L64) · [CUDA 内核](https://github.com/NVIDIA/TensorRT-LLM/blob/9a070ed709f3e8008a24efdc3dbbfc852b1bfc9a/cpp/tensorrt_llm/kernels/fusedCatFp8.cu) · [参考测试](https://github.com/NVIDIA/TensorRT-LLM/blob/9a070ed709f3e8008a24efdc3dbbfc852b1bfc9a/tests/unittest/_torch/thop/serial/test_fused_cat_fp8.py#L77-L196)

**信号**　两块 BF16 输入先按列拼接，随即按 128 个元素一组量化成 FP8。查看时间线，确定拼接、可能的连续化复制与量化多次出现，而且确实占用关键路径。若拼接结果还被别处复用，应先重新估算收益。

**改动**　融合内核按两块输入各自的行步长取值，直接生成 FP8 和缩放因子。对含 M 行、每行 128 个 BF16 的拼接结果，若旧实现完整写出再读入一次，中间结果对应 2 × M × 128 × 2 字节的逻辑读写。M = 4096 时为 2 MiB。这个数字不代表真实显存总线流量或加速比。

**反例**　用第一课的 stride 解释下方代码。两块视图都可能不连续，但只有一块满足末维步长为 1 这个必要条件。

```python
import torch
x = torch.empty((7, 128), dtype=torch.bfloat16)
a, b = x.split(64, dim=1)
c = x[:, ::2]
print(a.shape, a.stride(), c.shape, c.stride())
# 同为 [7,64]，步长分别为 (128,1) 和 (128,2)
```

**验证与回退**　核对 BF16、两块总宽度 128、行数、末维步长及向量化对齐。测试全零、奇数行、连续和切分视图。比较缩放因子和反量化结果，沿用任务约定容差，不能只看输出形状。上游有相应数值测试。自行接入时，对不满足条件的输入保留原拼接加量化路径，分别测首次编译后的稳态和端到端耗时。

**面试追问**　为什么不能强制所有输入先 contiguous？它有时会额外分配并复制，抵消融合节省的流量。也不能因为支持行间空隙，就宣称支持任意 stride。

## 案例三 · 变量已经释放，峰值显存为什么没降？

**来源**　[案例条目](https://github.com/NVIDIA/TensorRT-LLM/blob/78ac47966c9ca7de0836223573b59d99ef31001f/.claude/skills/perf-optimization-casebook/references/runtime-execution/free-mla-intermediates.md) · [已合并 PR #3286](https://github.com/NVIDIA/TensorRT-LLM/pull/3286) · [该版本的 attention.py](https://github.com/NVIDIA/TensorRT-LLM/blob/fbcf954d9c3a0499ad219fb149e8ca6877a45880/tensorrt_llm/_torch/modules/attention.py#L543-L591) · [PyTorch 内存管理](https://docs.pytorch.org/docs/main/notes/cuda.html#memory-management)

**信号**　多头潜在注意力（MLA）前向中，部分临时张量在最后一次使用后仍被引用。随着并发或序列长度增加，旧临时量可能与下一批分配重叠。

**改动**　上游缩短了部分中间结果的引用生命周期。作者也提醒峰值未必下降。把 Python 变量设为 None 只能移除这一处引用。其他切片可能仍共享底层存储，分配器也可能保留释放后的内存供后续重用。

**怎样证伪**　假设早先已有 12 GiB 峰值。后段原本需要 6 + 4 GiB，提前释放 4 GiB 后变成 6 GiB。两次全局峰值都仍是 12 GiB。这组数仅用于推导。若原先最高点恰好发生在两块内存重叠时，才有机会降低峰值。

**验证与回退**　各方案分别在干净进程预热，固定序列长度、并发、精度与缓存配置，进入待测区间前同步并重置峰值统计。记录峰值 allocated、峰值 reserved、输出和可通过的最大批次。先做同批次对照，再独立测试容量上限。检查别名和跨流使用，训练反向可能仍需张量，不能盲搬推理改动。输出改变或后续仍需访问时恢复原生命周期。

**面试追问**　为什么 nvidia-smi 没变？它无法单独告诉你本次前向的活跃张量峰值。还需要框架分配统计、峰值发生时间及容量测试。

## 怎么讲成自己的经验

先说「我阅读了哪个上游 PR」，接着说「我用什么简化实验隔离了哪一项变化」，最后说「我在哪个环境取得了哪些结果，还有什么不能证明」。未亲自完成的步骤保留在验证计划里。### 一分钟示范 · 只讲公开材料

> 我研究了 TensorRT-LLM 的一次主机端优化。案例提到 item 和同步，我先沿调用链找张量分配位置，发现其中一条路径的计数输入在 CPU 上。对这条路径，我会优先验证多层重复归约的成本。另一个容易混淆的问题是 CUDA 日志读回。可以用四组实验把它们拆开，再把层数降到一层，看计数外提的优势是否消失。如果有人说两项 Skill 一起用更慢，我还会分开看 Agent 的执行记录和最终程序的时间线，这两种变慢需要不同的证据。

把本机原始数据放在已忽略的 runs/ 与 traces/ 中，按[实验模板](../../report.md)整理可公开的结论。
