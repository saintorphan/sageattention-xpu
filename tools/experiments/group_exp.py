# group_exp.py : on captured attention inputs, what fraction of (16 query rows x 16 keys) tiles has any score within thr of its row's
# maximum, for different orderings of queries and keys? That fraction is what the kernel cannot skip.
import os, sys, math, numpy as np, torch
D = os.path.expanduser("~/xpu-tests/attn_dump"); dev = "xpu"
def load(n, c): return torch.from_numpy(np.fromfile(f"{D}/{n}{c}.f16", dtype=np.float16).reshape(8, -1, 128))
def kmeans(x, c, it=6):
    cen = x[torch.randperm(x.shape[0], device=x.device)[:c]].clone()
    for _ in range(it):
        a = (x @ cen.T - 0.5 * (cen * cen).sum(-1)).argmax(-1)
        cen = torch.zeros_like(cen).index_add_(0, a, x) / torch.bincount(a, minlength=c).clamp(min=1).unsqueeze(1)
    return cen, (x @ cen.T - 0.5 * (cen * cen).sum(-1)).argmax(-1)
torch.manual_seed(0)
for call in sys.argv[1:]:
    Q, K = load("q", call), load("k", call)
    N = Q.shape[1] // 16 * 16
    res = {}
    for h in (0, 3, 6):
        q = Q[h, :N].to(dev).float(); k = K[h, :N].to(dev).float()
        S = (q @ k.T) / math.sqrt(128); S -= S.amax(-1, keepdim=True)
        def frac(pq, pk, thr):
            A = S >= thr
            if pq is not None: A = A[pq]
            if pk is not None: A = A[:, pk]
            return A.view(N // 16, 16, N // 16, 16).any(3).any(1).float().mean().item()
        rowf = lambda thr: (S >= thr).view(N, N // 16, 16).any(2).float().mean().item()
        orders = {"natural": (None, None)}
        R = torch.randn(128, 12, device=dev)
        w = (2 ** torch.arange(12, device=dev)).float()
        hq = ((q @ R) > 0).float() @ w; hk = ((k @ R) > 0).float() @ w
        orders["lsh 12 bits, q and k"] = (hq.argsort(), hk.argsort())
        for c in (64, 256):
            cen, ak = kmeans(k, c)
            # order the clusters along their first principal direction so neighbouring clusters are similar
            u = torch.pca_lowrank(cen, q=1)[2][:, 0]; rank = (cen @ u).argsort().argsort()
            aq = (q @ cen.T).argmax(-1)        # the key cluster a query scores highest on
            orders[f"k-means {c}: keys by cluster, queries by best cluster"] = ((rank[aq].float() * N + torch.arange(N, device=dev)).argsort(), (rank[ak].float() * N + torch.arange(N, device=dev)).argsort())
            orders[f"k-means {c}: keys only"] = (None, orders[f"k-means {c}: keys by cluster, queries by best cluster"][1])
        # queries by the key they score highest on, keys natural
        orders["queries by position of best key"] = (S.argmax(-1).argsort(stable=True), None)
        for name, (pq, pk) in orders.items():
            res.setdefault(name, []).append([frac(pq, pk, t) for t in (-5.0, -7.0)])
        res.setdefault("single row (lower bound)", []).append([rowf(t) for t in (-5.0, -7.0)])
        del S, q, k
    print(f"call {call}: fraction of 16x16 tiles that must be computed, thr -5 / -7, mean of heads 0, 3, 6")
    for name, v in res.items():
        m = np.mean(v, 0); print(f"  {name:58s} {m[0]:.3f} / {m[1]:.3f}")
    sys.stdout.flush()
