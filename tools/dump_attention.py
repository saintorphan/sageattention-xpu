# dump_run.py <wgp args...> : run WanGP and save the inputs of a few large attention calls (8 heads) for kernel experiments
import os, sys, runpy, json
import torch, torch.nn.functional as F
OUT = os.path.expanduser("~/xpu-tests/attn_dump"); os.makedirs(OUT, exist_ok=True)
PICK = {5, 225, 380}
state = {"n": 0, "log": []}
_orig = F.scaled_dot_product_attention
def sdpa(q, k, v, *a, **kw):
    if q.dim() == 4 and q.shape[-2] > 20000:
        i = state["n"]; state["n"] += 1
        if i < 3 or i in PICK:
            state["log"].append({"call": i, "q": list(q.shape), "k": list(k.shape), "v": list(v.shape), "dtype": str(q.dtype),
                                 "kw": {x: (None if y is None else (list(y.shape) if hasattr(y, "shape") else y)) for x, y in kw.items()}, "nargs": len(a)})
            json.dump(state["log"], open(OUT + "/calls.json", "w"), indent=1)
        if i in PICK:
            for name, t in (("q", q), ("k", k), ("v", v)):
                t[0, :8].float().cpu().numpy().astype("float16").tofile(f"{OUT}/{name}{i}.f16")
            o = _orig(q, k, v, *a, **kw)
            o[0, :8].float().cpu().numpy().astype("float16").tofile(f"{OUT}/o{i}.f16")
            return o
    return _orig(q, k, v, *a, **kw)
F.scaled_dot_product_attention = sdpa
sys.argv = ["wgp.py"] + sys.argv[1:]
runpy.run_path("wgp.py", run_name="__main__")
