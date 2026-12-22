"""Transformer masked autoencoder (M1), same interface as TCNMAE and MambaMAE:
    model(x, valid, masked) -> reconstruction of x
"""
import torch
import torch.nn as nn


class TransformerMAE(nn.Module):
    def __init__(self, f, d=64, n_layers=2, heads=4, max_len=1024, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(f + 2, d)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, f)

    def encode(self, x, valid, masked):
        xin = x * (valid & ~masked).unsqueeze(-1)
        h = torch.cat([xin, (~valid).float().unsqueeze(-1), masked.float().unsqueeze(-1)], -1)
        h = self.inp(h) + self.pos[:, : x.shape[1]]
        return self.norm(self.enc(h, src_key_padding_mask=~valid))

    def forward(self, x, valid, masked):
        return self.out(self.encode(x, valid, masked))
