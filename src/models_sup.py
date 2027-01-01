"""Supervised classifiers, one per data view. Every model outputs one class score
vector per flow, so all are evaluated on the same flows."""
import torch
import torch.nn as nn
from src.mamba import MambaLayer, MambaMAE, RMSNorm
from src.tcn import TCNMAE
from src.transformer import TransformerMAE


class SeqClassifier(nn.Module):
    """Time-Series Mamba (M2) or Transformer (M1) over per-host flow windows.
    Input x (b, L, F), valid (b, L). Output (b, L, classes)."""

    def __init__(self, f, n_classes, kind="mamba", d=64, n_layers=2, scan="sequential"):
        super().__init__()
        self.enc = (MambaMAE(f, d=d, n_layers=n_layers, scan=scan) if kind == "mamba"
                    else TransformerMAE(f, d=d, n_layers=n_layers, max_len=64))
        self.enc.out = nn.Identity()                       # reconstruction head not used
        self.head = nn.Linear(d, n_classes)

    def forward(self, x, valid):
        return self.head(self.enc.encode(x, valid, torch.zeros_like(valid)))


class VisionMambaClassifier(nn.Module):
    """Vision Mamba (M3) over a window treated as an L x F image.

    The image is cut into patches of 1 flow x P features (a grid of L rows by F/P
    columns). Patch tokens get a learned row and column embedding (2-D position)
    and pass through bidirectional Mamba layers. Layers alternate between a
    row-major and a column-major scan of the grid (a two-direction cross-scan,
    as in VMamba). Each flow's class scores come from the mean of its row's tokens."""

    def __init__(self, f, n_classes, L=16, p=14, d=64, n_layers=2, scan="parallel"):
        super().__init__()
        assert f % p == 0
        self.L, self.p, self.cols = L, p, f // p
        self.embed = nn.Linear(p + 1, d)
        self.row = nn.Parameter(torch.zeros(1, L, 1, d))
        self.col = nn.Parameter(torch.zeros(1, 1, self.cols, d))
        nn.init.normal_(self.row, std=0.02); nn.init.normal_(self.col, std=0.02)
        self.layers = nn.ModuleList(MambaLayer(d, bidirectional=True, scan=scan) for _ in range(n_layers))
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x, valid):
        b, L, f = x.shape
        patches = (x * valid.unsqueeze(-1)).reshape(b, L, self.cols, self.p)
        pad = (~valid).float()[..., None, None].expand(b, L, self.cols, 1)
        h = self.embed(torch.cat([patches, pad], -1)) + self.row + self.col    # (b, L, cols, d)
        for i, layer in enumerate(self.layers):
            if i % 2 == 0:                                                      # row-major scan
                h = layer(h.reshape(b, L * self.cols, -1)).reshape(b, L, self.cols, -1)
            else:                                                               # column-major scan
                ht = h.transpose(1, 2).reshape(b, self.cols * L, -1)
                h = layer(ht).reshape(b, self.cols, L, -1).transpose(1, 2)
        return self.head(self.norm(h).mean(2))


class EGraphSAGE(nn.Module):
    """E-GraphSAGE (Lo et al., 2022) edge classifier (M4). Nodes are IP endpoints,
    edges are flows carrying their features. Node states start as ones; each layer
    averages messages built from [neighbour state, edge features] over all edges
    touching a node (both directions). Flows are classified from
    [source state, destination state, own features]."""

    def __init__(self, f, n_classes, d=64, n_layers=2):
        super().__init__()
        self.f, self.d = f, d
        dims = [f] + [d] * n_layers
        self.msg = nn.ModuleList(nn.Linear(dims[i] + f, d) for i in range(n_layers))
        self.upd = nn.ModuleList(nn.Linear(dims[i] + d, d) for i in range(n_layers))
        self.head = nn.Sequential(nn.Linear(2 * d + f, d), nn.ReLU(), nn.Dropout(0.1), nn.Linear(d, n_classes))

    def forward(self, src, dst, x, n):
        h = torch.ones(n, self.f)
        s = torch.cat([src, dst]); t = torch.cat([dst, src]); e = torch.cat([x, x])
        deg = torch.zeros(n).index_add_(0, t, torch.ones(len(t))).clamp(min=1).unsqueeze(1)
        for msg, upd in zip(self.msg, self.upd):
            m = torch.relu(msg(torch.cat([h[s], e], 1)))
            agg = torch.zeros(n, m.shape[1]).index_add_(0, t, m) / deg
            h = torch.relu(upd(torch.cat([h, agg], 1)))
        return self.head(torch.cat([h[src], h[dst], x], 1))


class TCNClassifier(nn.Module):
    """The earlier project's TCN (dilated 1-D convolutions, same encoder as TCNMAE)
    with a class head in place of the reconstruction head, for comparison."""

    def __init__(self, f, n_classes, ch=64):
        super().__init__()
        self.enc = TCNMAE(f, ch=ch)
        self.enc.out = nn.Conv1d(ch, n_classes, 1)

    def forward(self, x, valid):
        return self.enc(x, valid, torch.zeros_like(valid))


class DeepMLP(nn.Module):
    """Deeper per-flow classifier: 4 hidden layers by default (FlowMLP has 2), each
    Linear, LayerNorm, GELU, Dropout. Still one flow at a time, no context."""

    def __init__(self, f, n_classes, hidden=(256, 256, 128, 64), dropout=0.2):
        super().__init__()
        layers, d = [], f
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, n_classes))

    def forward(self, x):
        return self.net(x)


class FlowMLP(nn.Module):
    """Per-flow baseline with no context."""

    def __init__(self, f, n_classes, d=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(f, d), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(d, d), nn.ReLU(), nn.Linear(d, n_classes))

    def forward(self, x):
        return self.net(x)
