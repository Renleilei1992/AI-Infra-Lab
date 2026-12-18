# 02 · 一次读写能完成加偏置和激活吗

[上一个实验](../01-profiling/README.md) · [参考代码](reference.py) · [测试](../../tests/test_reference.py) · [路线](../../docs/roadmap.md)

**起点**　提供可执行的 PyTorch 参考实现和边界测试。CUDA 前向 kernel 留给学习者实现。

对于 M 行、N 列的输入，每一行共用长度为 N 的 bias。目标为 `out[i,j] = max(0, x[i,j] + bias[j])`。第一版只处理同设备、连续、非空、FP32、无需梯度的输入。

## 先在 CPU 上把契约说清楚

按[部署指南](../../docs/setup.md)构建 cpu 服务。若只构建了 gpu，可把命令中的 cpu 换成 gpu，参考测试仍在 CPU 执行。

```bash
docker compose run --rm cpu test -p "test_reference.py"
```

手算 `x=[[-1,2,-2],[1,1,0]]`、`bias=[1,-2,1]`。对照测试，解释为什么用列号选 bias。把 bias 改成 [1,N]，PyTorch 广播仍可能成功，为什么这里要拒绝？

## 再实现 CUDA 版本

1. 在 GPU 服务中执行 `docker compose run --rm gpu toolchain`，核对容器内的 nvcc、C++ 编译器和 PyTorch 构建。参考 [CUDA 入门](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html) 和 [PyTorch 自定义算子](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)。
2. 每线程先处理一个元素。用足够宽的整数计算线性下标 k，检查 k 小于 M × N，再用 k % N 取列号。绑定层检查设备、类型、形状、布局与梯度要求，在输入设备的当前 CUDA stream 发射并检查错误。
3. 以参考实现为准，用 `torch.testing.assert_close` 对比 [1,1]、[17,257]、[128,512]、[1024,4096]。单独加入零、负数、尾部不足整块、不同 stream 和错误输入测试。已有测试只检查参考实现，必须另测候选 kernel。
4. 分开报告预热后的 CUDA Event 时间和调用端同步计时。对照 eager 的两步写法。若和编译版本比较，单列编译时间，核实基线是否已融合。

**算一笔账**　假设两步实现完整写出再读入 FP32 中间矩阵，融合后理论上少一次写和一次读，共 8MN 字节。[1024,4096] 对应 32 MiB。这是逻辑读写量，缓存命中与编译优化会改变真实显存流量。

**验收**　给出正确性结果和各形状计时，解释一个无收益的可能原因。若该算子占串行程序的 10%，算子耗时减半后，总耗时从 100 降至 95。下一课要验证这 5 个单位能否抵消分派与检查成本。
