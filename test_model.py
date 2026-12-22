import pytest
import torch
from model import Hierarchy, VectorQuantizerEMA


def test_ema_and_gradient():
    book = VectorQuantizerEMA(4, 2, 0.25)
    x = torch.ones(2, 2, 4, 4, requires_grad=True)
    old = book.embeddings.clone()
    _, q, p = book(x)
    assert not torch.equal(book.embeddings, old)
    assert 1 <= p <= 4
    q.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


def test_eval_read_only():
    m = Hierarchy(16, 4, 8)
    x = torch.ones(2, 1, 64, 64)
    m.initialize_books(x)
    m.eval()
    old = {k: v.clone() for k, v in m.named_buffers()}
    with pytest.raises(ValueError):
        m.initialize_books(x)
    with torch.no_grad():
        _, y, *_ = m(x)
    assert y.shape == x.shape
    for k, v in m.named_buffers():
        assert torch.equal(v, old[k])


def test_two_levels():
    m = Hierarchy(16, 4, 8)
    x = torch.zeros(2, 1, 64, 64)
    t, b = m.encode(x)
    assert t.shape == (2, 4, 8, 8) and b.shape == (2, 4, 16, 16)
    loss, y, *_ = m(x)
    (loss + y.square().mean()).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()
    )
