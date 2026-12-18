"""Two independent changes to a synthetic loop. No model or external services."""
import argparse
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import torch

# A balanced four-sequence crossover. Each variant visits each position once.
ORDERS = (("base", "A", "AB", "B"), ("A", "B", "base", "AB"),
          ("B", "AB", "A", "base"), ("AB", "base", "B", "A"))


def workload(device, steps, layers):
    # Alternate the batch to expose a stale count reused across steps.
    lengths = (torch.tensor([8, 7, 4, 5], device="cpu"),
               torch.tensor([2, 5, 4, 5], device="cpu"))
    x = torch.arange(24 * 128, device=device, dtype=torch.float32).reshape(24, 128)
    return x / 4096, [lengths[i % 2] for i in range(steps)], layers


def run(case, x, batches, layers):
    hoist, defer = "A" in case, "B" in case
    values = []
    for lengths in batches:
        if hoist:
            rows = lengths.sum().item()
        y = x
        for _ in range(layers):
            if not hoist:
                rows = lengths.sum().item()
            y = y[:rows] + 0.125
        scalar = y.sum()
        values.append(scalar if defer else scalar.item())
    return torch.stack(values).cpu().tolist() if defer else values


def effects(row):
    return {
        "A_without_B": row["base"] - row["A"],
        "A_with_B": row["B"] - row["AB"],
        "B_without_A": row["base"] - row["B"],
        "B_with_A": row["A"] - row["AB"],
        "interaction": row["AB"] - row["A"] - row["B"] + row["base"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace-dir", type=Path, help="new directory for separate traces")
    args = parser.parse_args()
    if min(args.steps, args.layers, args.rounds) < 1:
        parser.error("steps, layers and rounds must be positive")
    if args.rounds % 4:
        parser.error("rounds must be a multiple of four")
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.version.cuda):
        parser.error("NVIDIA CUDA unavailable. Use --device cpu for the CPU control.")
    for path in (args.output, args.trace_dir):
        if path and path.exists():
            parser.error(f"choose a fresh path: {path}")
    torch.set_num_threads(1)
    x, batches, layers = workload(args.device, args.steps, args.layers)

    def sync():
        if x.is_cuda:
            torch.cuda.synchronize()

    def check(values, reference):
        torch.testing.assert_close(torch.tensor(values, dtype=torch.float64),
                                   torch.tensor(reference, dtype=torch.float64),
                                   rtol=0, atol=0)

    # The same device and reduction are used in all four paths.
    reference = run("base", x, batches, layers)
    for case in ORDERS[0]:
        run(case, x, batches[:10], layers)
    rows = []
    for i in range(args.rounds):
        row = {}
        for case in ORDERS[i % 4]:
            sync()
            start = perf_counter()
            values = run(case, x, batches, layers)
            sync()
            row[case] = (perf_counter() - start) * 1000 / args.steps
            check(values, reference)
        rows.append(row)

    contrasts = [effects(row) for row in rows]
    report = {
        "device": args.device, "python": platform.python_version(),
        "torch": torch.__version__, "cuda_build": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if x.is_cuda else None,
        "capability": torch.cuda.get_device_capability() if x.is_cuda else None,
        "cpu_threads": torch.get_num_threads(), "steps": args.steps,
        "layers": layers, "rounds": args.rounds, "warmup_steps": min(args.steps, 10),
        "checks": "all scalar sequences match base", "ms_per_step": rows,
        "median_ms_per_step": {k: median(r[k] for r in rows) for k in rows[0]},
        "paired_ms": contrasts,
        "median_paired_ms": {k: median(r[k] for r in contrasts) for k in contrasts[0]},
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    if args.trace_dir:
        from torch.profiler import ProfilerActivity, profile
        args.trace_dir.mkdir(parents=True)
        activities = [ProfilerActivity.CPU]
        if x.is_cuda:
            activities.append(ProfilerActivity.CUDA)
        for case in ORDERS[0]:
            sync()
            with profile(activities=activities, record_shapes=True) as prof:
                run(case, x, batches[:4], layers)
                sync()
            prof.export_chrome_trace(str(args.trace_dir / f"{case}.json"))


if __name__ == "__main__":
    main()
