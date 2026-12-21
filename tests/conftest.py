import pytest
import torch


def pick_device():
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


@pytest.fixture(scope="session")
def device():
    return pick_device()


def metrics(out, ref):
    """Cosine similarity and relative L1 error, the two numbers SageAttention reports."""
    a, b = out.float().flatten(), ref.float().flatten()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    rel_l1 = ((a - b).abs().sum() / b.abs().sum()).item()
    return cos, rel_l1
