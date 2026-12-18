# 01 · 从内存地址到 GPU 等待

一位同事给训练服务加了每步日志，吞吐随之下降。日志里只有一个浮点数。你会先查磁盘、显存带宽、算子，还是线程等待？

先把问题缩小到“把一个结果交给 Python”。本课分三次完成。第一次读懂数据在哪里，第二次看谁在等谁，第三次用一次对照实验决定能给出什么结论。

先完成[容器验收](setup.md)。文中的独立 Python 片段可在容器内运行，宿主命令从仓库根目录执行。只构建了 cpu 服务时，将下文的 gpu 服务名改为 cpu。

## 1　内存里的六个数

把张量（Tensor）想成**一段存储和一套寻址规则**。在下面的稠密张量例子里，同一段存储可以被不同形状的视图使用。用 C++ 表达二维寻址会很直观。

```cpp
#include <cstdint>
using Index = std::int64_t;
// base 指向底层存储的起点，步长以元素为单位。假设下标已检查。
float read(const float* base, Index offset, Index s0, Index s1, Index i, Index j) {
    return base[offset + i * s0 + j * s1];
}
```

| 名词 | 在这个例子里怎么读 |
| --- | --- |
| shape 形状 | [2, 3] 表示两行三列 |
| dtype 数据类型 | float32 每个元素占 4 字节，六个数共 24 字节有效数据 |
| stride 步长 | (3, 1) 表示向下一行跨 3 个元素，向右一列跨 1 个元素 |
| storage offset 存储偏移 | 从底层存储起点到视图首元素的距离，单位也是元素 |
| device 设备 | 这些数据放在 CPU 内存还是 GPU 显存中 |
| contiguous 连续布局 | 本例按逻辑行遍历时，元素在底层依次相邻 |

```python
import torch
x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
y = x.T
z = y.contiguous()
print(y[1, 0], z[1, 0])  # 两处都是 1
```

![张量的逻辑行列和底层存储。转置后值 1 仍在原存储的偏移 1，连续副本中它位于新存储的偏移 2。](figures/layout.svg)

**先算再跑。** y[1,0] 的偏移是 1×1 + 0×3 = 1，z[1,0] 的偏移是 1×2 + 0×1 = 2。它们相对各自存储起点的字节偏移是 4 和 8。转置改变了索引解释方式。这里的连续化分配了新存储并按逻辑顺序复制。对本来就连续的输入调用 contiguous() 可以直接返回原张量。

```bash
docker compose run --rm gpu layout
```

打开[寻址实验源码](../labs/01-profiling/layout.py)，预测最后一行。将 y[1,0] 改成 99 后，x[0,1] 和 z[1,0] 各是多少？再看切片 x[:,1:] 的首元素，为什么它的 offset 是 1？如果自己写的 kernel 只按行优先公式 i×列数+j 读取 y，会把哪个数当成 y[1,0]？

<details>
<summary>核对寻址结果</summary>

x 与 y 共用存储，所以 x 变成 99，z 仍为 1。切片跳过了第一个元素。在改写前，错误公式会从原存储的偏移 2 读到 2，正确值为 1。算子可以支持步长、拒绝不支持的布局，或先复制再计算。选择第三种时，复制时间必须计入整体成本。

</details>

## 2　谁提交，谁执行，谁等结果

**Host 与 Device** 指主机端和设备端。以独立显卡为例，CPU 运行 Python 和框架调度代码，GPU 从显存读取数据并执行并行计算。显存容量决定能放下多少数据，带宽描述单位时间能搬多少字节，延迟描述一次动作要等多久。很小的结果也可能在一长串任务后面排队。

| 层级 | 例子 | 性能排查时看什么 |
| --- | --- | --- |
| 模型层 | Linear、ReLU | 输入输出形状，调用次数 |
| 算子 Operator | 矩阵乘、加法、归约 | 框架选了哪个实现，有没有复制 |
| 内核 Kernel | 设备上并行执行的程序 | 运行时长、数量与间隙 |
| 流 Stream | 有序提交 GPU 工作的队列 | 同一流内的先后依赖，跨流等待 |
| 同步 Synchronization | CPU 需要一个已就绪的结果 | 谁在等，等完才可以提交什么 |

一个算子可能触发多个内核，多个算子也可能被融合。对第一个全连接层，输入 [128,256] 乘上转置后的权重 [256,512]，得到 [128,512]，再加偏置。单看矩阵乘，按一次乘加算 2 次浮点运算，工作量为 2×128×256×512 = 33,554,432 FLOP。FLOP 是工作量，FLOP/s 才是速率。输入本身只有 128×256×4 = 128 KiB，训练还需要权重、激活、梯度和临时空间。

### 跟踪一次训练

| 代码 | 一次 step 内发生了什么 |
| --- | --- |
| optimizer.zero_grad() | 清理上一次的参数梯度 |
| logits = model(x) | 前向传播。一个 batch 有 128 个样本，每个样本从 256 个特征经 512 个隐藏单元得到 16 个分数 |
| loss = criterion(logits, y) | 将分数与 128 个类别标签比较，得到表示误差的标量张量 |
| loss.backward() | 反向传播。沿计算图计算损失对参数的梯度 |
| optimizer.step() | 优化器使用梯度更新参数，下一步才会用到新权重 |

**关键区别**　在 CUDA 上，主机提交工作后往往可以继续运行。loss.detach() 让这个结果脱离自动求导图，数据仍在原设备上。loss.item() 要返回 Python 数值，如果结果还没准备好，调用线程就要等。即使没有一行磁盘写入，等待也可能发生。

![三个训练步骤的单流示意。逐步取值让下一步提交推迟，末尾读回允许 CPU 提前提交。](figures/timeline.svg)

**图中是模拟时间，以下按默认参数计算。** 假设每步 CPU 提交用 2 个时间单位，单流 GPU 计算用 5，每次读回固定用 1。逐步读回共 3×(2+5+1)=24，合并读回共 2+3×5+1=18。两次 GPU 计算总量相同。真实程序还要承担暂存、合并和拷贝开销，收益可以消失甚至反转。

### 计时为什么容易错

```python
import time
import torch
if torch.cuda.is_available():
    x = torch.randn(1024, 1024, device="cuda")
    for _ in range(10):
        y = x @ x
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(50):
        y = x @ x
    submitted = time.perf_counter()
    torch.cuda.synchronize()
    done = time.perf_counter()
    print("host loop ms", (submitted - start) * 1000)
    print("end to end ms", (done - start) * 1000)
```

第一段时间覆盖主机循环，期间 GPU 可能已经执行了一部分。第二段覆盖整批工作完成前的墙钟时间。两者相减只代表末尾额外等待及同步调用开销。设备同步还可能等待其他流，测量时尽量隔离工作负载。要测特定流上的区间，可继续读 CUDA Event。

## 3　用证据回复性能工单

先完成[环境准备](setup.md)。在仓库根目录执行以下命令。没有 CUDA 时将服务名 gpu 和文件名中的 cuda 都换成 cpu，结论只覆盖 CPU 路径。

```bash
docker compose run --rm gpu benchmark --output runs/cuda-b128.json --trace
docker compose run --rm gpu benchmark --batch-size 1024 --output runs/cuda-b1024.json
```

[实验说明](../labs/01-profiling/README.md)给出了测量细节。先比较同一批大小内的两种策略，再看扩大批大小后趋势是否改变。每次重跑请用新文件名。

1. **排除算错。** 确认设备、输入、精度和随机种子。每对 loss 都在容差内一致才继续比较。本实验只检查 loss 序列，不能据此证明任意算子都正确。
2. **看整体。** 每对计算 each − deferred，正数表示本轮延后取值用时更短。保留每轮差值。两组中位数之差和配对差值的中位数可能不同。
3. **看时间线。** 在两份 trace 中查找 aten::item，再沿 CPU 线程看下一次提交，向下对齐 GPU 轨道。逐步取值时若下一批工作推迟、对应空档在合并后缩短，才更支持同步解释。只有事件次数不足以判断瓶颈。
4. **尝试推翻。** 如果移除逐步取值后仍然慢，检查 stack、复制、其他同步点和测量波动。若两组差异方向反复变化，先重复测量。固定合成数据没有覆盖磁盘、网络及真实数据加载。

<details>
<summary>看看一份 CPU 自检记录，练习拒绝过强的结论</summary>

以下是历史自检记录，复测时另记当前容器版本。Python 3.12.16，PyTorch 2.16.0+cpu，单线程，FP32，batch 128，种子 17，每策略预热 20 步，五对各 80 步。数值检查通过。单位为 ms/step。

| 策略 | 轮 1 | 轮 2 | 轮 3 | 轮 4 | 轮 5 | 中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| each | 1.7043 | 1.4068 | 1.3956 | 1.5065 | 1.3114 | 1.4068 |
| deferred | 1.9853 | 1.2561 | 1.5396 | 1.4622 | 1.2803 | 1.4622 |

延后取值在五对中有三对更快，但其策略中位数更大。额外采样八步时，aten::item 次数从 8 降到 0。这些数据表明取值路径变了，速度优势不稳定。没有 CUDA 轨道，不能推断 GPU 等待。

</details>

**交付练习**　按[一页模板](report.md)写出已观察到的现象、支持证据、一个竞争解释、下一次只改哪一项。若日志要求每步即时触发异常告警，延后读回会改变业务时效，提出一个允许的最大延迟并测试分组读取。

## 4　按问题选择资料

只读当前卡住的部分。完成右栏的小任务就可以停。

| 卡点 | 选读材料 | 读完能做什么 |
| --- | --- | --- |
| 训练框架在系统中扮演什么角色 | [AIInfra 中文概述 04](https://github.com/Infrasys-AI/AIInfra/blob/main/00Summary/04TrainingStack.md) | 用自己的话说明框架和硬件各做一件什么事 |
| 看不懂张量索引 | [动手学深度学习 2.1](https://zh.d2l.ai/chapter_preliminaries/ndarray.html) 的索引和切片、[PyTorch Tensor Views](https://docs.pytorch.org/docs/main/tensor_view.html) | 手算一个切片的地址，验证共享存储 |
| 不理解为什么要等 | [CUDA 异步执行](https://docs.pytorch.org/docs/main/notes/cuda.html#asynchronous-execution)、[减少同步](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html#avoid-unnecessary-cpu-gpu-synchronization) | 指出哪一行会等待，解释计时边界 |
| 第一次读 trace | [GPU MODE 第一讲](https://github.com/gpu-mode/lectures#lecture-1-profiling-and-integrating-cuda-kernels-in-pytorch)、[Profiler 教程](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) | 从 CPU 调用追到一次设备工作，或说明缺少哪条轨道 |
| 想检查生成代码 | [KernelBench](https://github.com/ScalingIntelligence/KernelBench) 中的正确性与性能评估 | 写下两条独立的验收条件，留到第二课使用 |

**进入下一课的条件**　能手算一次转置寻址，能解释提交与完成的差异，能用自己的结果回复一次性能工单。若设备尚不可用，标记 GPU 实测待补，先做[算子契约与 CPU 参考测试](../labs/02-bias-relu/README.md)。
