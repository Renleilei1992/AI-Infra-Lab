# 01 · 训练循环为什么会等一个数字

[图解导学](../../docs/01-foundations.md) · [环境准备](../../docs/setup.md) · [脚本](benchmark.py) · [下一课](../02-bias-relu/README.md)

**问题**　假如训练期间需要保存每一步的 loss，但只在最后看曲线，什么时候把它取回 Python 更合适？

## 先读懂一个 step

在[训练入门](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html)中找到以下五步，再在脚本的 `run()` 中各画一条线。

| 调用 | 发生了什么 | 检查点 |
| --- | --- | --- |
| `optimizer.zero_grad` | 清掉上一步的梯度 | 参数仍然保留 |
| `model(x)` | 两层线性变换，中间做 ReLU | [B,256] → [B,512] → [B,16] |
| `criterion(..., y)` | 用 16 类打分和标签 [B] 算交叉熵 | 得到标量张量 |
| `loss.backward()` | 沿计算图求参数梯度 | 参数还没更新 |
| `optimizer.step()` | 用梯度更新参数 | 下一步会读到新权重 |

B 是批大小。脚本重复使用同一批合成数据，方便比较执行过程。即使 loss 下降，也无法据此判断模型对新数据的表现。

## 做一个公平的对照

先写下假设。例如，GPU 上逐步读回标量可能让 CPU 无法提前提交下一步工作。如果计算本身占据大部分时间，改变读回时机带来的差异可能很小。

- **each** 每步调用 `loss.item()`，Python 马上拿到数值。CUDA 上若结果尚未就绪，主机需要等待。
- **deferred** 每步保留 `loss.detach()`，最后统一 `stack` 并拷回。这样会额外持有标量并付出合并开销，长任务可以尝试每 K 步收集一次。

在仓库根目录运行。没有 CUDA 时换为 `--device cpu`，输出文件名也改用 cpu。重复实验时换文件名以保留原始数据。

```bash
python labs/01-profiling/benchmark.py --device cuda --output runs/cuda-b128.json --trace
python labs/01-profiling/benchmark.py --device cuda --batch-size 1024 --output runs/cuda-b1024.json
```

每个策略预热 20 步。随后测 5 对，每轮 80 步，先后顺序交替。每轮恢复相同权重，使用无动量 SGD。CUDA 计时前后等待设备完成，计时包含策略自身的收集工作。每对都检查完整 loss 序列，JSON 保存所有轮次的时间及最后一对的 loss。

## 怎么读结果

1. 先检查设备与 `loss_check`。再看 `ms_per_step` 每个位置配对的差值。正负反复变化时，再独立运行几次。只报最快一轮会丢掉什么信息？
2. 用本地 Chrome Trace 兼容查看器分别打开 `traces/<编号>/each.json` 和 `deferred.json`。找 `aten::item`、拷贝和同步事件，沿 CPU 线程看后续提交，再对齐 GPU stream 的空档。两边都有计时边界的同步。若只有 CPU 轨道，记录采集限制。
3. 单独采样的 8 步用于看顺序。Profiler 本身会改变开销，请用前面的正式计时比较速度。CPU 汇总表前八项可能没有 `item`，要查完整时间线。
4. 对比两种 batch 的策略差异。若怀疑 `stack` 成本掩盖了等待，尝试第三组，每 8 步读回一次。保持记录的 loss 数量一致。

**示范如何下结论**　一轮 CPU 自检中，8 步采样里 each 出现 8 次 `aten::item`，deferred 出现 0 次。这说明代码走了不同的取值路径。要说明 GPU 发生了等待，还需 CUDA 时间线和重复计时。两组相减也无法单独量出一次同步的成本。

**验收**　按[模板](../../docs/report.md)记录原始数据，解释一个可能的等待点，给出能推翻解释的观察。没有稳定收益也是有效发现。

延伸阅读 · [减少同步](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html) · [PyTorch Profiler](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)

## 选做 · 分开验证两项优化

读 [NVIDIA 案例一](../../docs/cases/nvidia/README.md)，再跑[四组对照](../../docs/cases/nvidia/ablation.md)。比较主机重复计数与结果读回，分别评估程序耗时和 Agent 的选择行为。
