"""Check the service contract without downloading data or saving hardware identifiers."""
import argparse
import json
import platform
import tempfile
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile


def check(device):
    print("Python", platform.python_version(), "PyTorch", torch.__version__,
          "CUDA build", torch.version.cuda, "requested", device)
    if device == "cuda":
        if not torch.version.cuda or not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable: check the host driver, Docker GPU access and image")
        print("GPU", torch.cuda.get_device_name(0), "compute capability",
              torch.cuda.get_device_capability(0))
    for dest in ("runs", "traces"):
        with tempfile.TemporaryFile(dir=dest) as probe:
            probe.write(b"ok")
    print("PASS: writable runs/ and traces/")
    x = torch.ones((128, 128), device=device)
    expected = torch.full_like(x, 128)
    torch.testing.assert_close(x @ x, expected, rtol=0, atol=0)
    if device == "cuda":
        torch.cuda.synchronize()
    print("PASS: FP32 matrix multiply on", x.device)
    activities = [ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities) as prof:
        y = x @ x
        if device == "cuda":
            torch.cuda.synchronize()
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    with tempfile.TemporaryDirectory(dir="traces") as tmp:
        path = Path(tmp) / "check.json"
        prof.export_chrome_trace(str(path))
        events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    categories = {event.get("cat") for event in events}
    if "cpu_op" not in categories:
        raise SystemExit("No CPU operation track in profiler export")
    if device == "cuda" and "kernel" not in categories:
        raise SystemExit("CUDA computation passed, but no kernel track. Check CUPTI/profiler support.")
    print("PASS: profiler export and", "CPU + GPU tracks" if device == "cuda" else "CPU track")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda"))
    check(parser.parse_args().device)
