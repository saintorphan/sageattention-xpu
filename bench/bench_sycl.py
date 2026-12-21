import sys, time, torch, torch.nn.functional as F
from sageattention_xpu.sycl import attention
torch.manual_seed(0)
def run(shape_q, nk, dtype, skip=None, reps=3, label=""):
    q = torch.randn(*shape_q, device="xpu", dtype=torch.float32)
    k = torch.randn(*shape_q[:-2], nk, 128, device="xpu", dtype=torch.float32)
    v = torch.randn(*shape_q[:-2], nk, 128, device="xpu", dtype=torch.float32)
    q, k, v = (q * 1.5).to(dtype), k.to(dtype), v.to(dtype)
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float()) if q.numel() // 128 * nk < 2e8 else None
    o = attention(q, k, v, skip=skip); torch.xpu.synchronize()
    t = time.perf_counter()
    for _ in range(reps): o = attention(q, k, v, skip=skip)
    torch.xpu.synchronize(); ms = (time.perf_counter() - t) / reps * 1e3
    t = time.perf_counter()
    for _ in range(reps): o2 = F.scaled_dot_product_attention(q, k, v)
    torch.xpu.synchronize(); ms2 = (time.perf_counter() - t) / reps * 1e3
    msg = f"{label} q{tuple(shape_q)} nk={nk} {str(dtype)[6:]} skip={skip}: ours {ms:.2f} ms, torch {ms2:.2f} ms"
    if ref is not None:
        e = ((o.float() - ref).abs().sum() / ref.abs().sum()).item(); e2 = ((o2.float() - ref).abs().sum() / ref.abs().sum()).item()
        msg += f" | rel L1 ours {e:.5f} torch {e2:.5f} | finite {bool(torch.isfinite(o.float()).all())}"
    else:
        e = ((o.float() - o2.float()).abs().sum() / o2.float().abs().sum()).item(); msg += f" | rel L1 ours vs torch {e:.5f} | finite {bool(torch.isfinite(o.float()).all())}"
    print(msg, flush=True)
def flat():
    # flat attention over values with a mean: the sum before normalization is thousands of values
    q = torch.zeros(1, 2, 29010, 128, device="xpu", dtype=torch.bfloat16); k = torch.randn_like(q); v = torch.randn_like(q) * 0.5 + 30
    q[:, :, ::2] = torch.randn(1, 2, 14505, 128, device="xpu").to(q.dtype) * 3
    o = attention(q, k, v).float(); ref = F.scaled_dot_product_attention(q, k, v).float()
    print(f"flat rows, biased values: finite {bool(torch.isfinite(o).all())}, rel L1 vs torch {((o - ref).abs().sum() / ref.abs().sum()).item():.5f}, flat-row max abs diff {(o[:, :, 1::2] - ref[:, :, 1::2]).abs().max().item():.4f}", flush=True)
flat()
run((1, 2, 4096, 128), 4096, torch.bfloat16)
run((1, 2, 4096, 128), 4096, torch.float16)
run((2, 3, 1001, 128), 1001, torch.bfloat16, label="tails")
run((1, 4, 37, 128), 523, torch.float16, label="cross")
run((1, 8, 29010, 128), 29010, torch.bfloat16, label="minimax-8h")
run((1, 56, 29010, 128), 29010, torch.bfloat16, reps=2, label="minimax-56h")
run((1, 56, 29010, 128), 29010, torch.bfloat16, reps=2, skip=-5.0, label="minimax-56h")
