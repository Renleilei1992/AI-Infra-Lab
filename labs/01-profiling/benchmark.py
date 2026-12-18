"""实验 01 | 训练一个小型 MLP，比较逐步取回 loss 与延后取回的开销。
python benchmark.py             # 只测量
python benchmark.py --trace     # 测量后额外导出两份时间线
依赖 PyTorch，无需下载数据或模型。CPU 模式只用来熟悉训练流程。
"""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch
from torch import nn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path, help="write a new JSON report")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args()
    if min(args.steps, args.pairs, args.batch_size) < 1:
        parser.error("steps, pairs and batch size must be positive")

    if args.output and args.output.exists():
        parser.error("output already exists, choose a new file")
    gpu = args.device != "cpu" and torch.cuda.is_available()
    if args.device == "cuda" and not gpu:
        parser.error("CUDA unavailable, use --device cpu to practice")
    device = torch.device("cuda" if gpu else "cpu")
    if not gpu:
        torch.set_num_threads(1)  # 让小矩阵的 CPU 练习使用固定线程数
    print("PyTorch", torch.__version__, "CUDA build", torch.version.cuda)
    print("Device", torch.cuda.get_device_name(0) if gpu else "CPU（仅练习流程）")
    print("Batch", args.batch_size, "Steps", args.steps, "Pairs", args.pairs)
    torch.manual_seed(17)
    x = torch.randn(args.batch_size, 256, device=device)
    y = torch.randint(0, 16, (args.batch_size,), device=device)
    model = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 16)).to(device)
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    criterion = nn.CrossEntropyLoss()
    # 不使用动量，便于每次从相同状态开始。
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

    def sync():
        if gpu:
            torch.cuda.synchronize()

    def run(mode, steps):
        model.load_state_dict(initial)
        sync()
        start = time.perf_counter()
        values = []
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            # 两种模式都收集所有 loss。延迟模式只保存脱离计算图的标量。
            values.append(loss.item() if mode == "each" else loss.detach())
        if mode == "deferred":
            values = torch.stack(values).cpu().tolist()
        sync()
        elapsed_ms = (time.perf_counter() - start) * 1000 / steps
        return elapsed_ms, torch.tensor(values)

    times = {"each": [], "deferred": []}
    for mode in times:
        run(mode, 20)
    for i in range(args.pairs):
        history = {}
        for mode in (list(times) if i % 2 == 0 else list(reversed(times))):
            ms, history[mode] = run(mode, args.steps)
            times[mode].append(ms)
        torch.testing.assert_close(history["each"], history["deferred"], rtol=1e-4, atol=1e-5)
    print("Loss (first, last)", history["each"][[0, -1]].tolist())
    for mode, samples in times.items():
        print(mode, "ms/step", [round(v, 4) for v in samples],
              "median", round(statistics.median(samples), 4))
    print("这是两种日志策略的端到端耗时，包含收集开销，不能直接当作单个算子耗时。")

    if args.output:
        report = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_build": torch.version.cuda,
            "device": device.type,
            "gpu_name": torch.cuda.get_device_name(0) if gpu else None,
            "cpu_threads": torch.get_num_threads(),
            "seed": 17, "dtype": str(x.dtype), "batch_size": args.batch_size,
            "steps": args.steps, "pairs": args.pairs, "warmup_steps_per_mode": 20,
            "loss_check": "passed", "last_pair_loss": {
                mode: values.tolist() for mode, values in history.items()
            },
            "ms_per_step": times,
            "median_ms_per_step": {k: statistics.median(v) for k, v in times.items()},
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print("Report:", args.output)

    if args.trace:
        from torch.profiler import ProfilerActivity, profile
        activities = [ProfilerActivity.CPU]
        if gpu:
            activities.append(ProfilerActivity.CUDA)
        folder = Path("traces") / str(time.time_ns())
        folder.mkdir(parents=True)
        for mode in times:
            with profile(activities=activities, record_shapes=True) as prof:
                run(mode, 8)
            prof.export_chrome_trace(str(folder / (mode + ".json")))
            print(mode, prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=8))
        print("Trace files:", folder.resolve())


if __name__ == "__main__":
    main()
