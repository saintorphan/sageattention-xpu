"""Time PyTorch SDPA (the baseline to beat) and sageattention-xpu backends on WanGP-like shapes.

python bench/bench_attention.py [--n 4096 16384 32760] [--heads 40] [--dim 128]
Reports milliseconds and attention TFLOPS (4 * B * H * N^2 * D / t), and the accuracy of each backend
against SDPA. The reference backend is only run where its N x N score matrix fits.
"""
import argparse
import time

import torch
import torch.nn.functional as F

from sageattention_xpu import available_backends, sageattn


def sync(dev):
    getattr(torch, dev).synchronize() if dev != "cpu" else None


def bench(fn, dev, iters):
    fn(); sync(dev)
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    sync(dev)
    return (time.perf_counter() - t) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[4096, 16384, 32760])
    ap.add_argument("--heads", type=int, default=40)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--reference-max-n", type=int, default=8192)
    a = ap.parse_args()
    dev = "xpu" if torch.xpu.is_available() else "cpu"
    dt = getattr(torch, a.dtype)
    name = torch.xpu.get_device_name(0) if dev == "xpu" else "cpu"
    print(f"device {name}, torch {torch.__version__}, heads {a.heads}, dim {a.dim}, {a.dtype}")
    print(f"{'N':>7} {'backend':>10} {'ms':>9} {'TFLOPS':>7} {'cos':>8} {'relL1':>7}")
    for n in a.n:
        q, k, v = (torch.randn(1, a.heads, n, a.dim, device=dev, dtype=dt) for _ in range(3))
        flops = 4 * a.heads * n * n * a.dim
        ref = F.scaled_dot_product_attention(q, k, v)
        t = bench(lambda: F.scaled_dot_product_attention(q, k, v), dev, a.iters)
        print(f"{n:>7} {'sdpa':>10} {t*1e3:>9.2f} {flops/t/1e12:>7.1f} {'-':>8} {'-':>7}")
        for be in available_backends():
            if be == "reference" and n > a.reference_max_n:
                continue
            out = sageattn(q, k, v, backend=be)
            x, y = out.float().flatten(), ref.float().flatten()
            cos = F.cosine_similarity(x, y, dim=0).item()
            rel = ((x - y).abs().sum() / y.abs().sum()).item()
            t = bench(lambda: sageattn(q, k, v, backend=be), dev, max(1, a.iters // 2))
            print(f"{n:>7} {be:>10} {t*1e3:>9.2f} {flops/t/1e12:>7.1f} {cos:>8.5f} {rel:>7.4f}")


if __name__ == "__main__":
    main()
