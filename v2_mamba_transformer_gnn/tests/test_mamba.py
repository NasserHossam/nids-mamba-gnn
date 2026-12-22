import torch
from src.mamba import MambaMAE, MambaMixer, selective_scan
from src.tcn import masked_loss, random_mask
from src.transformer import TransformerMAE

F_DIM = 28


def batch(b=4, l=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, l, F_DIM, generator=g)
    valid = torch.ones(b, l, dtype=torch.bool)
    valid[0, l // 2:] = False                       # one padded window
    return x, valid


def test_scan_matches_naive_recurrence():
    torch.manual_seed(0)
    b, l, e, n = 2, 7, 3, 4
    u, delta = torch.randn(b, l, e), torch.rand(b, l, e)
    A, B, C, D = -torch.rand(e, n), torch.randn(b, l, n), torch.randn(b, l, n), torch.randn(e)
    y, _ = selective_scan(u, delta, A, B, C, D)
    for bi in range(b):
        for ei in range(e):
            h = torch.zeros(n)
            for t in range(l):
                h = torch.exp(delta[bi, t, ei] * A[ei]) * h + delta[bi, t, ei] * B[bi, t] * u[bi, t, ei]
                ref = (h * C[bi, t]).sum() + D[ei] * u[bi, t, ei]
                assert torch.allclose(y[bi, t, ei], ref, atol=1e-5)


def test_mixer_is_causal():
    torch.manual_seed(0)
    mix = MambaMixer(16)
    x = torch.randn(2, 10, 16)
    x2 = x.clone()
    x2[:, 6:] += 5.0                                 # change only the future
    assert torch.allclose(mix(x)[:, :6], mix(x2)[:, :6], atol=1e-5)


def test_streaming_step_matches_full_forward():
    torch.manual_seed(0)
    m = MambaMAE(F_DIM, d=32, n_layers=2, bidirectional=False).eval()
    x, _ = batch(b=3, l=12)
    valid = torch.ones(3, 12, dtype=torch.bool)
    masked = torch.zeros(3, 12, dtype=torch.bool)
    with torch.no_grad():
        full = m(x, valid, masked)
        state = m.init_state(3)
        for t in range(12):
            out, state = m._step(x[:, t], state, masked=False)
            assert torch.allclose(out, full[:, t], atol=1e-4)


def test_streaming_score_uses_history_only():
    torch.manual_seed(0)
    m = MambaMAE(F_DIM, d=32, bidirectional=False).eval()
    x, _ = batch(b=2, l=5)
    state = m.init_state(2)
    for t in range(4):
        _, state = m.step(x[:, t], state)
    err, _ = m.step(x[:, 4], state)
    assert err.shape == (2,) and torch.isfinite(err).all()


def test_shapes_and_padding_ignored_in_loss():
    for model in (MambaMAE(F_DIM, d=32), TransformerMAE(F_DIM, d=32)):
        x, valid = batch()
        masked = random_mask(valid)
        assert model(x, valid, masked).shape == x.shape
        x2 = x.clone()
        x2[0, 8:] = 99.0                             # garbage in padded slots
        torch.manual_seed(1)
        a = masked_loss(model.eval(), x, valid, masked)
        b = masked_loss(model.eval(), x2, valid, masked)
        assert torch.allclose(a, b, atol=1e-5)


def test_bidirectional_sees_the_future():
    torch.manual_seed(0)
    m = MambaMAE(F_DIM, d=32, bidirectional=True).eval()
    x, _ = batch(b=2, l=10)
    valid = torch.ones(2, 10, dtype=torch.bool)
    masked = torch.zeros(2, 10, dtype=torch.bool)
    x2 = x.clone()
    x2[:, 8:] += 5.0
    assert not torch.allclose(m(x, valid, masked)[:, :6], m(x2, valid, masked)[:, :6])


def test_loss_decreases_on_a_tiny_batch():
    torch.manual_seed(0)
    m = MambaMAE(F_DIM, d=32)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    x, valid = batch(b=8)
    masked = random_mask(valid)
    first = masked_loss(m, x, valid, masked).item()
    for _ in range(60):
        opt.zero_grad()
        loss = masked_loss(m, x, valid, masked)
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first


def test_parallel_scan_matches_sequential():
    from src.mamba import selective_scan_parallel
    torch.manual_seed(0)
    for l in (1, 5, 16, 37):
        u, delta = torch.randn(2, l, 6), torch.rand(2, l, 6)
        A, B, C, D = -torch.rand(6, 4) * 3, torch.randn(2, l, 4), torch.randn(2, l, 4), torch.randn(6)
        y1, h1 = selective_scan(u, delta, A, B, C, D)
        y2, h2 = selective_scan_parallel(u, delta, A, B, C, D)
        assert torch.allclose(y1, y2, atol=1e-4) and torch.allclose(h1, h2, atol=1e-4)
