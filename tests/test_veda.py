"""Veda block-sparse attention: the reference against an independent per-tile loop, and the native kernel (when built)
against the reference."""
import pytest
import torch

from sageattention_xpu import veda

DEVICE = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"


def _case(tiles=6, heads=2, width=4, seed=0, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    slots = tiles * veda.TILE
    q, k, v = (torch.randn(slots, heads, 128, generator=g).to(DEVICE, dtype) for _ in range(3))
    index = torch.zeros(heads, tiles, width, dtype=torch.int32)
    count = torch.zeros(heads, tiles, dtype=torch.int32)
    for h in range(heads):
        for t in range(tiles):
            others = [x for x in torch.randperm(tiles, generator=g).tolist() if x != t]
            kept = [t] + others[:int(torch.randint(0, width, (1,), generator=g))]   # the diagonal is always kept
            index[h, t, :len(kept)] = torch.tensor(kept, dtype=torch.int32)
            count[h, t] = len(kept)
    valid = torch.full((tiles,), veda.TILE, dtype=torch.int32)
    valid[-1] = 77                                                                 # padding in the last key tile
    return q, k, v, index.to(DEVICE), count.to(DEVICE), valid.to(DEVICE)


def _loop(q, k, v, index, count, valid):
    out = torch.empty_like(q)
    T = veda.TILE
    for h in range(q.shape[1]):
        for t in range(q.shape[0] // T):
            keys = torch.cat([torch.arange(j * T, j * T + int(valid[j])) for j in index[h, t, :count[h, t]].tolist()]).to(q.device)
            s = q[t * T:(t + 1) * T, h].float() @ k[keys, h].float().T / 128 ** 0.5
            out[t * T:(t + 1) * T, h] = (torch.softmax(s, -1) @ v[keys, h].float()).to(q.dtype)
    return out


def test_reference_matches_loop():
    case = _case()
    got, ref = veda.reference_attend(*case), _loop(*case)
    assert (got.float() - ref.float()).abs().max() < 2e-2


@pytest.mark.skipif(DEVICE != "xpu" or veda._load_native() is None, reason="native Veda kernel not built")
def test_native_matches_reference():
    case = _case(tiles=24, heads=4, width=8)
    got, ref = veda.attend(*case), veda.reference_attend(*case)
    rel = (got.float() - ref.float()).abs().sum() / ref.float().abs().sum()
    assert rel < 2e-2                                                             # INT8 scores: about 1.5% on real activations


@pytest.mark.skipif(DEVICE != "xpu" or veda._load_native() is None, reason="native Veda kernel not built")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_native_edges(dtype):
    q, k, v, index, count, valid = _case(tiles=12, heads=3, width=6, seed=1, dtype=dtype)
    count[1, 4] = 0                          # a query tile that keeps nothing: zeros
    valid[7] = 0                             # a key tile of padding only
    index[2, 5, :2] = torch.tensor([7, 7], dtype=torch.int32, device=DEVICE)
    count[2, 5] = 2                          # ... and the only tile a query tile keeps: zeros as well
    got, ref = veda.attend(q, k, v, index, count, valid), veda.reference_attend(q, k, v, index, count, valid)
    assert torch.isfinite(got).all()
    assert got[4 * veda.TILE:5 * veda.TILE, 1].abs().max() == 0
    assert got[5 * veda.TILE:6 * veda.TILE, 2].abs().max() == 0
    rel = (got.float() - ref.float()).abs().sum() / ref.float().abs().sum()
    assert rel < 2e-2
