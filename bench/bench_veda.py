"""Veda block-sparse kernel against the dense XMX kernel and PyTorch SDPA, at MiniMax H3's size (243 frames at 832x480).

    ~/venvs/xpu/bin/python bench/bench_veda.py [--heads 56] [--slots 29056] [--check]
The kept key tiles are random (the diagonal always kept); time should follow the kept fraction.
"""
import argparse, time
import torch
import torch.nn.functional as F
from sageattention_xpu import veda
from sageattention_xpu.sycl import attention


def timed(fn, reps=3):
    fn(); torch.xpu.synchronize()
    t = time.perf_counter()
    for _ in range(reps): fn()
    torch.xpu.synchronize()
    return (time.perf_counter() - t) / reps * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, default=56)
    ap.add_argument("--slots", type=int, default=29056)
    ap.add_argument("--check", action="store_true", help="also compare with the reference (slow at full size)")
    a = ap.parse_args()
    T, N, H = veda.TILE, a.slots, a.heads
    tiles = N // T
    q, k, v = (torch.randn(N, H, 128, device="xpu", dtype=torch.bfloat16) for _ in range(3))
    valid = torch.full((tiles,), T, dtype=torch.int32, device="xpu"); valid[-1] = T - (a.slots - 29010 if a.slots >= 29010 else 0)
    qh, kh, vh = (x.transpose(0, 1).contiguous() for x in (q, k, v))
    dense = timed(lambda: attention(qh, kh, vh))
    sdpa = timed(lambda: F.scaled_dot_product_attention(qh, kh, vh))
    print(f"N={N} H={H}: SDPA {sdpa:.1f} ms, dense XMX kernel {dense:.1f} ms")
    g = torch.Generator().manual_seed(0)
    for frac in (1.0, 0.5, 0.25, 0.1):
        width = max(1, round(tiles * frac))
        index = torch.empty(H, tiles, width, dtype=torch.int32)
        for h in range(H):
            for t in range(tiles):
                others = torch.randperm(tiles, generator=g)
                others = others[others != t][:width - 1]
                index[h, t] = torch.cat([torch.tensor([t]), others]).int()
        index = index.to("xpu")
        count = torch.full((H, tiles), width, dtype=torch.int32, device="xpu")
        ms = timed(lambda: veda.attend(q, k, v, index, count, valid))
        line = f"  kept {frac:4.0%} ({width:3d}/{tiles} tiles): {ms:7.1f} ms  ({ms / dense:4.2f}x dense)"
        if a.check:
            sub = slice(0, 2)
            ref = veda.reference_attend(q[:, sub], k[:, sub], v[:, sub], index[sub], count[sub], valid)
            got = veda.attend(q[:, sub].contiguous(), k[:, sub].contiguous(), v[:, sub].contiguous(), index[sub].contiguous(), count[sub].contiguous(), valid)
            line += f"  rel L1 {((got.float() - ref.float()).abs().sum() / ref.float().abs().sum()).item():.2e}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
