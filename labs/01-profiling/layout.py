"""Inspect dense strided views on CPU. No CUDA or datasets required."""
import torch


def describe(name, t, base):
    offsets = [
        [t.storage_offset() + i * t.stride(0) + j * t.stride(1)
         for j in range(t.size(1))]
        for i in range(t.size(0))
    ]
    same = t.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
    print(f"{name}: shape={tuple(t.shape)}, stride={t.stride()}, "
          f"offset={t.storage_offset()}, contiguous={t.is_contiguous()}, "
          f"same_storage={same}, logical_bytes={t.numel() * t.element_size()}")
    print("  values ", t.tolist())
    print("  offsets", offsets)
    return offsets


def main():
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    y = x.T
    z = y.contiguous()
    for name, tensor in [("x", x), ("y", y), ("z", z), ("x[:, 1:]", x[:, 1:])]:
        describe(name, tensor, x)
    torch.testing.assert_close(y, z)
    y[1, 0] = 99
    print("After writing y[1, 0]:", x[0, 1].item(), z[1, 0].item())
    assert x[0, 1].item() == 99 and z[1, 0].item() == 1


if __name__ == "__main__":
    main()
