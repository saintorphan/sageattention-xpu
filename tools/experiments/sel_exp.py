# sel_exp.py : could a sparse kernel skip the score product too? Keys in k-means clusters, queries in groups of 16 sorted by best
# cluster. A (group, cluster) block is computed when a centroid test passes. Reports the share of all scores computed and the
# probability mass lost (mean and worst 1% of rows), against an oracle that knows the true scores.
import os, sys, math, numpy as np, torch
D = os.path.expanduser("~/xpu-tests/attn_dump"); dev = "xpu"
def load(n, c): return torch.from_numpy(np.fromfile(f"{D}/{n}{c}.f16", dtype=np.float16).reshape(8, -1, 128))
def kmeans(x, c, it=3, sample=8192):
    xs = x[torch.randperm(x.shape[0], device=x.device)[:sample]]; cen = xs[:c].clone()
    for _ in range(it):
        a = (xs @ cen.T - 0.5 * (cen * cen).sum(-1)).argmax(-1)
        cen = torch.zeros_like(cen).index_add_(0, a, xs) / torch.bincount(a, minlength=c).clamp(min=1).unsqueeze(1)
    return cen
torch.manual_seed(0)
C = 256
for call in sys.argv[1:]:
    Q, K = load("q", call), load("k", call); N = Q.shape[1] // 16 * 16
    out = {}
    for h in (0, 3, 6):
        q = Q[h, :N].to(dev).float(); k = K[h, :N].to(dev).float(); sc = 1 / math.sqrt(128)
        cen = kmeans(k, C); ak = (k @ cen.T - 0.5 * (cen * cen).sum(-1)).argmax(-1); size = torch.bincount(ak, minlength=C).float()
        cs = (q @ cen.T) * sc                                   # query x centroid scores
        pq = (cs.argmax(-1) * N + torch.arange(N, device=dev)).argsort()
        P = torch.softmax((q @ k.T) * sc, -1)                   # true probabilities
        mass = torch.zeros(N, C, device=dev).index_add_(1, ak, P)[pq].view(N // 16, 16, C)     # mass of each row in each cluster
        S = (q @ k.T) * sc; S -= S.amax(-1, keepdim=True)
        hot = torch.zeros(N, C, device=dev).index_add_(1, ak, (S >= -5.0).float())[pq].view(N // 16, 16, C).sum(1) > 0   # oracle
        del S, P
        g = cs[pq].view(N // 16, 16, C); rel = (g - g.amax(-1, keepdim=True)).amax(1)   # best centroid score of the group, relative
        def report(name, sel):
            comp = (sel.float() * size).sum() / (N // 16 * N); lost = 1 - (mass * sel[:, None, :]).sum(-1).flatten()
            out.setdefault(name, []).append([comp.item(), lost.mean().item(), lost.quantile(0.99).item()])
        report("oracle (-5)", hot)
        for tau in (2.0, 3.0, 4.0, 6.0): report(f"centroid within {tau}", rel >= -tau)
        for top in (32, 64, 96): report(f"top {top} clusters per group", rel >= rel.topk(top, -1).values[:, -1:])
        del q, k, mass
    print(f"call {call}: share of scores computed, mass lost mean / worst 1% of rows (heads 0, 3, 6)")
    for n, v in out.items():
        m = np.mean(v, 0); print(f"  {n:28s} computed {m[0]:.3f}  lost {m[1]:.4f} / {m[2]:.4f}")
    sys.stdout.flush()
