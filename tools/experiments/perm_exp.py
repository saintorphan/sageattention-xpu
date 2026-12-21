# perm_exp.py : run the kernel on captured inputs with queries and keys reordered by key cluster; time and error against FP32 attention
import os, sys, math, time, numpy as np, torch
from sageattention_xpu.sycl import attention
D = os.path.expanduser("~/xpu-tests/attn_dump"); dev = "xpu"
def load(n, c): return torch.from_numpy(np.fromfile(f"{D}/{n}{c}.f16", dtype=np.float16).reshape(8, -1, 128)).to(dev)
def kmeans(x, c, it, sample):
    idx = torch.randperm(x.shape[0], device=x.device)[:sample]; xs = x[idx]
    cen = xs[:c].clone()
    for _ in range(it):
        a = (xs @ cen.T - 0.5 * (cen * cen).sum(-1)).argmax(-1)
        cen = torch.zeros_like(cen).index_add_(0, a, xs) / torch.bincount(a, minlength=c).clamp(min=1).unsqueeze(1)
    return cen
def perms(q, k, c, it=3, sample=4096):
    N = q.shape[0]; cen = kmeans(k, c, it, sample)
    u = torch.pca_lowrank(cen.cpu(), q=1)[2][:, 0].to(dev); rank = (cen @ u).argsort().argsort()
    ak = (k @ cen.T - 0.5 * (cen * cen).sum(-1)).argmax(-1); aq = (q @ cen.T).argmax(-1)
    ar = torch.arange(N, device=dev)
    return (rank[aq] * N + ar).argsort(), (rank[ak] * N + ar).argsort()
def t(fn, reps=3):
    fn(); torch.xpu.synchronize(); s = time.perf_counter()
    for _ in range(reps): fn()
    torch.xpu.synchronize(); return (time.perf_counter() - s) / reps * 1e3
torch.manual_seed(0)
for call in sys.argv[1:]:
    Q, K, V = load("q", call), load("k", call), load("v", call)
    rows = torch.arange(11, Q.shape[1], 97, device=dev)
    ref = torch.stack([torch.softmax((Q[h, rows].float() @ K[h].float().T) / math.sqrt(128), -1) @ V[h].float() for h in range(8)])
    err = lambda o: ((o[:, rows].float() - ref).abs().sum() / ref.abs().sum()).item()
    q4, k4, v4 = Q[None].to(torch.bfloat16), K[None].to(torch.bfloat16), V[None].to(torch.bfloat16)
    print(f"call {call}: torch SDPA {t(lambda: torch.nn.functional.scaled_dot_product_attention(q4, k4, v4)):.1f} ms, err {err(torch.nn.functional.scaled_dot_product_attention(q4, k4, v4)[0]):.4f}")
    for c in (0, 64, 256):
        if c:
            P = [perms(Q[h].float(), K[h].float(), c) for h in range(8)]
            pq = torch.stack([p[0] for p in P]); pk = torch.stack([p[1] for p in P])
            g = lambda x, p: x.gather(1, p[:, :, None].expand(-1, -1, 128))[None].contiguous()
            qp, kp, vp = g(Q, pq).to(torch.bfloat16), g(K, pk).to(torch.bfloat16), g(V, pk).to(torch.bfloat16)
            back = lambda o: torch.empty_like(o[0]).scatter_(1, pq[:, :, None].expand(-1, -1, 128), o[0])
        else:
            qp, kp, vp = q4, k4, v4; back = lambda o: o[0]
        line = f"  {'natural order' if not c else f'k-means {c}':14s}"
        for skip in (None, -7.0, -5.0, -4.0):
            ms = t(lambda: attention(qp, kp, vp, skip=skip)); e = err(back(attention(qp, kp, vp, skip=skip)))
            line += f" | skip {skip}: {ms:.1f} ms, err {e:.4f}"
        print(line, flush=True)
