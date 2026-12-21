import math

import pytest
import torch
import torch.nn.functional as F

from sageattention_xpu import sageattn
from sageattention_xpu.quant import quant_per_block, smooth_k
from conftest import metrics


def sdpa_fp32(q, k, v, is_causal=False):
    return F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=is_causal)


def rand_qkv(device, b=1, h=4, n=512, d=128, dtype=torch.float16, seed=0, k_offset=0.0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q, k, v = (torch.randn(b, h, n, d, generator=g) for _ in range(3))
    k = k + k_offset * torch.randn(1, h, 1, d, generator=g)       # shared channel offsets, like real K
    return (t.to(device=device, dtype=dtype) for t in (q, k, v))


@pytest.mark.parametrize("n", [128, 777, 2048])
@pytest.mark.parametrize("d", [64, 128])
def test_matches_sdpa(device, n, d):
    q, k, v = rand_qkv(device, n=n, d=d)
    cos, rel = metrics(sageattn(q, k, v), sdpa_fp32(q, k, v))
    assert cos > 0.999 and rel < 0.03, (cos, rel)


def test_causal(device):
    q, k, v = rand_qkv(device, n=640)
    cos, rel = metrics(sageattn(q, k, v, is_causal=True), sdpa_fp32(q, k, v, is_causal=True))
    assert cos > 0.999 and rel < 0.03, (cos, rel)


def test_nhd_layout_and_bf16(device):
    q, k, v = rand_qkv(device, n=384, dtype=torch.bfloat16)
    ref = sdpa_fp32(q, k, v)
    out = sageattn(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), tensor_layout="NHD").transpose(1, 2)
    assert out.dtype == torch.bfloat16
    cos, rel = metrics(out, ref)
    assert cos > 0.999 and rel < 0.03, (cos, rel)


def test_gqa(device):
    q, _, _ = rand_qkv(device, h=8, n=256)
    _, k, v = rand_qkv(device, h=2, n=256, seed=1)
    ref = sdpa_fp32(q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1))
    cos, rel = metrics(sageattn(q, k, v), ref)
    assert cos > 0.999 and rel < 0.03, (cos, rel)


def test_smoothing_does_not_change_exact_attention(device):
    q, k, v = rand_qkv(device, n=256, k_offset=8.0, dtype=torch.float32)
    ks, _ = smooth_k(k)
    torch.testing.assert_close(sdpa_fp32(q, ks, v), sdpa_fp32(q, k, v), atol=1e-4, rtol=1e-4)


def test_smoothing_rescues_int8_with_k_outliers(device):
    q, k, v = rand_qkv(device, n=1024, k_offset=20.0)
    ref = sdpa_fp32(q, k, v)
    cos_s, rel_s = metrics(sageattn(q, k, v), ref)
    cos_n, rel_n = metrics(sageattn(q, k, v, backend="reference", do_smooth_k=False), ref)
    assert rel_s < 0.03 and rel_s < rel_n, (rel_s, rel_n)


def test_quant_roundtrip_error_is_bounded(device):
    x = torch.randn(1, 2, 300, 64, device=device)
    q8, s = quant_per_block(x, 64)
    back = q8.float() * s.repeat_interleave(64, -1)[..., :300, None]
    assert (back - x).abs().max() <= s.max() * 0.5 + 1e-6


def test_unbuilt_backend_says_so(device):
    q, k, v = rand_qkv(device, n=64)
    with pytest.raises(NotImplementedError):
        sageattn(q, k, v, backend="triton")
