"""Time-Series Mamba (M2) in plain PyTorch, so it runs on a CPU.

The official mamba-ssm kernels need CUDA. This module implements the same
selective state-space block (Gu and Dao, 2023) with an explicit scan over time,
following the structure of mamba.py (Torres, 2024).

MambaMAE has the same interface as TCNMAE in src/tcn.py:
    model(x, valid, masked) -> reconstruction of x
so random_mask, masked_loss and window_scores from src/tcn.py work unchanged.

Shapes: b = batch, l = sequence length, d = model width, e = inner width
(expand * d), n = SSM state size.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def selective_scan(u, delta, A, B, C, D, h0=None):
    """Sequential selective scan.

    u, delta: (b, l, e)   A: (e, n)   B, C: (b, l, n)   D: (e,)
    h_t = exp(delta_t * A) * h_{t-1} + delta_t * B_t * u_t
    y_t = <h_t, C_t> + D * u_t
    Returns y (b, l, e) and the last state h (b, e, n).
    """
    b, l, e = u.shape
    dA = torch.exp(delta.unsqueeze(-1) * A)                      # (b, l, e, n)
    dBu = (delta * u).unsqueeze(-1) * B.unsqueeze(2)             # (b, l, e, n)
    h = u.new_zeros(b, e, A.shape[1]) if h0 is None else h0
    ys = []
    for t in range(l):
        h = dA[:, t] * h + dBu[:, t]
        ys.append((h * C[:, t].unsqueeze(1)).sum(-1))
    return torch.stack(ys, 1) + u * D, h


def selective_scan_parallel(u, delta, A, B, C, D):
    """Same result as selective_scan, computed with a Hillis-Steele prefix scan:
    log2(l) vectorised steps instead of l Python steps, at the cost of more memory.

    The recurrence h_t = a_t * h_{t-1} + b_t is a scan with the associative
    operator (a1, b1) o (a2, b2) = (a1 * a2, a2 * b1 + b2). All a_t are in (0, 1],
    so products never overflow."""
    a = torch.exp(delta.unsqueeze(-1) * A)                       # (b, l, e, n)
    h = (delta * u).unsqueeze(-1) * B.unsqueeze(2)               # (b, l, e, n)
    l, k = u.shape[1], 1
    while k < l:
        h = torch.cat([h[:, :k], a[:, k:] * h[:, :-k] + h[:, k:]], 1)
        a = torch.cat([a[:, :k], a[:, k:] * a[:, :-k]], 1)
        k *= 2
    y = (h * C.unsqueeze(2)).sum(-1) + u * D
    return y, h[:, -1]


class MambaMixer(nn.Module):
    """One selective SSM mixer (the inside of a Mamba block)."""

    def __init__(self, d, n=16, expand=2, k=4, dt_rank=None, scan="sequential"):
        super().__init__()
        e = expand * d
        self.scan = selective_scan_parallel if scan == "parallel" else selective_scan
        self.e, self.n, self.k = e, n, k
        self.dt_rank = dt_rank or math.ceil(d / 16)
        self.in_proj = nn.Linear(d, 2 * e, bias=False)
        self.conv = nn.Conv1d(e, e, k, groups=e, padding=k - 1)   # depthwise, causal after trim
        self.x_proj = nn.Linear(e, self.dt_rank + 2 * n, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, e)
        # S4D-real initialisation: A = -[1..n] per channel
        self.A_log = nn.Parameter(torch.log(torch.arange(1, n + 1).float()).repeat(e, 1))
        self.D = nn.Parameter(torch.ones(e))
        self.out_proj = nn.Linear(e, d, bias=False)
        # dt bias so that softplus(bias) starts in [1e-3, 1e-1]
        dt = torch.exp(torch.rand(e) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def _ssm_params(self, xc):
        dbc = self.x_proj(xc)
        dt, B, C = dbc.split([self.dt_rank, self.n, self.n], -1)
        return F.softplus(self.dt_proj(dt)), B, C

    def forward(self, x):
        l = x.shape[1]
        xi, z = self.in_proj(x).chunk(2, -1)
        xc = F.silu(self.conv(xi.transpose(1, 2))[..., :l].transpose(1, 2))
        delta, B, C = self._ssm_params(xc)
        y, _ = self.scan(xc, delta, -torch.exp(self.A_log), B, C, self.D)
        return self.out_proj(y * F.silu(z))

    def init_state(self, b, device=None):
        return (torch.zeros(b, self.e, self.k - 1, device=device),
                torch.zeros(b, self.e, self.n, device=device))

    def step(self, x, state):
        """One time step for streaming. x: (b, d). Returns (b, d) and the new state."""
        conv_buf, h = state
        xi, z = self.in_proj(x).chunk(2, -1)
        window = torch.cat([conv_buf, xi.unsqueeze(-1)], -1)        # (b, e, k)
        xc = F.silu((window * self.conv.weight.squeeze(1)).sum(-1) + self.conv.bias)
        delta, B, C = self._ssm_params(xc)
        A = -torch.exp(self.A_log)
        h = torch.exp(delta.unsqueeze(-1) * A) * h + (delta * xc).unsqueeze(-1) * B.unsqueeze(1)
        y = (h * C.unsqueeze(1)).sum(-1) + xc * self.D
        return self.out_proj(y * F.silu(z)), (window[..., 1:], h)


class MambaLayer(nn.Module):
    """Pre-norm residual layer. Bidirectional = a forward mixer plus a mixer on the
    reversed sequence (Vim style), summed."""

    def __init__(self, d, n=16, expand=2, bidirectional=True, scan="sequential"):
        super().__init__()
        self.norm = RMSNorm(d)
        self.fwd = MambaMixer(d, n, expand, scan=scan)
        self.bwd = MambaMixer(d, n, expand, scan=scan) if bidirectional else None

    def forward(self, x):
        h = self.norm(x)
        out = self.fwd(h)
        if self.bwd is not None:
            out = out + self.bwd(h.flip(1)).flip(1)
        return x + out

    def step(self, x, state):
        if self.bwd is not None:
            raise RuntimeError("streaming needs a causal (bidirectional=False) model")
        out, state = self.fwd.step(self.norm(x), state)
        return x + out, state


class MambaMAE(nn.Module):
    """Masked-reconstruction Time-Series Mamba over per-host flow windows.

    Inputs follow TCNMAE: x (b, l, f) scaled flow features, valid (b, l) True for
    real flows, masked (b, l) True for flows hidden from the model."""

    def __init__(self, f, d=64, n_layers=2, n=16, expand=2, bidirectional=True, scan="sequential"):
        super().__init__()
        self.inp = nn.Linear(f + 2, d)
        self.layers = nn.ModuleList(MambaLayer(d, n, expand, bidirectional, scan)
                                    for _ in range(n_layers))
        self.norm = RMSNorm(d)
        self.out = nn.Linear(d, f)

    @staticmethod
    def _features(x, valid, masked):
        xin = x * (valid & ~masked).unsqueeze(-1)
        return torch.cat([xin, (~valid).float().unsqueeze(-1), masked.float().unsqueeze(-1)], -1)

    def encode(self, x, valid, masked):
        h = self.inp(self._features(x, valid, masked))
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)

    def forward(self, x, valid, masked):
        return self.out(self.encode(x, valid, masked))

    def init_state(self, b):
        return [layer.fwd.init_state(b) for layer in self.layers]

    def _step(self, x, state, masked):
        b = x.shape[0]
        valid = torch.ones(b, 1, dtype=torch.bool)
        m = torch.full((b, 1), masked, dtype=torch.bool)
        h = self.inp(self._features(x.unsqueeze(1), valid, m)).squeeze(1)
        new = []
        for layer, s in zip(self.layers, state):
            h, s = layer.step(h, s)
            new.append(s)
        return self.out(self.norm(h)), new

    @torch.no_grad()
    def step(self, x, state):
        """Streaming score for one new flow per host (causal models only).

        x: (b, f). The flow is first predicted from the host's history alone
        (fed as masked), then the state is advanced with the real flow.
        Returns the per-flow squared error (b,) and the new state."""
        pred, _ = self._step(x, state, masked=True)
        _, new = self._step(x, state, masked=False)
        return ((pred - x) ** 2).mean(-1), new
