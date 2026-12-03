"""Class balancing for the supervised models: a class-conditional tabular GAN and SMOTE.

The GAN is a conditional WGAN-GP (Gulrajani et al., 2017) with two ideas taken
from CTGAN (Xu et al., 2019): the class is fed to both networks as a one-hot
condition, and each training batch draws its class uniformly ("training by
sampling") so rare classes get as many updates as common ones. Low-cardinality
columns (protocol, flags, ...) are snapped to values seen in training.
The ctgan package itself is not used because it would downgrade pandas.
"""
import numpy as np, torch, torch.nn as nn
from sklearn.neighbors import NearestNeighbors

CLIP = 5.0


class _G(nn.Module):
    def __init__(self, f, c, z=64, h=256):
        super().__init__()
        self.z = z
        self.net = nn.Sequential(nn.Linear(z + c, h), nn.BatchNorm1d(h), nn.ReLU(),
                                 nn.Linear(h, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Linear(h, f))

    def forward(self, onehot):
        z = torch.randn(len(onehot), self.z)
        return CLIP * torch.tanh(self.net(torch.cat([z, onehot], 1)) / CLIP)


class _D(nn.Module):
    def __init__(self, f, c, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(f + c, h), nn.LeakyReLU(0.2), nn.Dropout(0.3),
                                 nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Dropout(0.3), nn.Linear(h, 1))

    def forward(self, x, onehot):
        return self.net(torch.cat([x, onehot], 1))


class CondTabularGAN:
    def __init__(self, n_classes, steps=3000, batch=500, n_critic=5, gp=10.0, seed=11, log=print):
        self.c, self.steps, self.batch, self.n_critic, self.gp = n_classes, steps, batch, n_critic, gp
        self.seed, self.log = seed, log

    def fit(self, x, y, classes):
        """x: (n, f) scaled features, y: (n,) class ids. Learns only the listed classes."""
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        f = x.shape[1]
        self.classes = list(classes)
        X = torch.from_numpy(np.ascontiguousarray(x))
        pos = {k: np.flatnonzero(y == k) for k in self.classes}
        sizes = np.array([len(pos[k]) for k in self.classes])
        starts = np.r_[0, np.cumsum(sizes)[:-1]]
        flat = np.concatenate([pos[k] for k in self.classes])
        # columns with few distinct values are snapped back onto them after sampling
        self.snap = {j: np.unique(x[:, j]) for j in range(f) if len(np.unique(x[:, j])) <= 64}
        self.G, self.D = _G(f, self.c), _D(f, self.c)
        og = torch.optim.Adam(self.G.parameters(), 1e-4, betas=(0.5, 0.9))
        od = torch.optim.Adam(self.D.parameters(), 1e-4, betas=(0.5, 0.9))

        def real_batch():
            ci = rng.integers(len(self.classes), size=self.batch)   # uniform over classes
            rows = flat[starts[ci] + (rng.random(self.batch) * sizes[ci]).astype(np.int64)]
            return X[rows], self._onehot(np.asarray(self.classes)[ci])

        for step in range(self.steps):
            for _ in range(self.n_critic):
                xr, oh = real_batch()
                xf = self.G(oh).detach()
                a = torch.rand(len(xr), 1)
                xi = (a * xr + (1 - a) * xf).requires_grad_(True)
                g = torch.autograd.grad(self.D(xi, oh).sum(), xi, create_graph=True)[0]
                loss_d = self.D(xf, oh).mean() - self.D(xr, oh).mean() + self.gp * ((g.norm(2, 1) - 1) ** 2).mean()
                od.zero_grad(); loss_d.backward(); od.step()
            _, oh = real_batch()
            loss_g = -self.D(self.G(oh), oh).mean()
            og.zero_grad(); loss_g.backward(); og.step()
            if step % 500 == 0 or step == self.steps - 1:
                self.log(f"GAN step {step}: D {loss_d.item():.3f}  G {loss_g.item():.3f}")
        self.G.eval()
        return self

    def _onehot(self, ks):
        oh = torch.zeros(len(ks), self.c)
        oh[torch.arange(len(ks)), torch.as_tensor(np.asarray(ks), dtype=torch.long)] = 1.0
        return oh

    @torch.no_grad()
    def sample(self, k, n):
        out = []
        for i in range(0, n, 4096):
            out.append(self.G(self._onehot(np.full(min(4096, n - i), k))).numpy())
        x = np.concatenate(out) if out else np.zeros((0, len(self.snap)), np.float32)
        for j, vals in self.snap.items():
            pos = np.clip(np.searchsorted(vals, x[:, j]), 1, len(vals) - 1)
            left, right = vals[pos - 1], vals[pos]
            x[:, j] = np.where(np.abs(x[:, j] - left) <= np.abs(x[:, j] - right), left, right)
        return x.astype(np.float32)


def smote(x_class, n, k=5, seed=11):
    """n synthetic rows for one class by interpolating towards a random same-class neighbour."""
    rng = np.random.default_rng(seed)
    if n <= 0:
        return np.zeros((0, x_class.shape[1]), np.float32)
    if len(x_class) < 2:
        return np.repeat(x_class, n, 0).astype(np.float32)
    nn_ = NearestNeighbors(n_neighbors=min(k + 1, len(x_class))).fit(x_class)
    idx = nn_.kneighbors(x_class, return_distance=False)[:, 1:]
    base = rng.integers(len(x_class), size=n)
    nb = idx[base, rng.integers(idx.shape[1], size=n)]
    lam = rng.random((n, 1))
    return (x_class[base] + lam * (x_class[nb] - x_class[base])).astype(np.float32)


def needed(y, classes, target):
    cnt = np.bincount(y, minlength=max(classes) + 1)
    return {k: int(max(0, target - cnt[k])) for k in classes}
