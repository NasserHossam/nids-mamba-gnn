"""Load the whole dataset (or every step-th slice of it).

Returns {"train": part, "val": part, "test": part}, where a part is a dict of
arrays: x (n, 28) scaled float32, y, slice, src, dst. The test part also has
"seen": True where the same 28 feature values occur in a training flow.
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.features import to_matrix
from src.supervised import CLASSES, FEATURES, SLICE

SEED = 11


def _mark_seen(parts):
    def hashes(x):
        return pd.util.hash_pandas_object(pd.DataFrame(x), index=False).to_numpy()
    parts["test"]["seen"] = np.isin(hashes(parts["test"]["x"]), hashes(parts["train"]["x"]))
    return parts


def split_slices(y, how="random", step=1):
    """Give every full slice of SLICE consecutive flows to train, val or test
    (70 / 15 / 15), stratified by the rarest class the slice contains."""
    n_slices = len(y) // SLICE
    ids = np.arange(n_slices)[::step]
    counts = np.stack([np.bincount(y[i * SLICE:(i + 1) * SLICE], minlength=len(CLASSES)) for i in ids])
    total = counts.sum(0)
    rarest_first = sorted(range(len(CLASSES)), key=lambda c: total[c])
    group = np.array([next(c for c in rarest_first if row[c]) for row in counts])
    rng = np.random.default_rng(SEED)
    out = {"train": [], "val": [], "test": []}
    for g in np.unique(group):
        members = ids[group == g]
        n = len(members)
        k = max(1, round(0.15 * n)) if n >= 3 else 0
        members = members[::-1] if how == "time" else rng.permutation(members)   # time: latest is test
        out["test"].extend(members[:k])
        out["val"].extend(members[k:2 * k])
        out["train"].extend(members[2 * k:])
    return {name: np.sort(np.array(v, dtype=np.int64)) for name, v in out.items()}


def load_full(path, how="random", step=1):
    """All 16.9M flows. The scaler is fitted on the training slices only.
    step > 1 keeps every step-th slice (for quick tests)."""
    y = pq.read_table(path, columns=["y"]).column("y").to_numpy().astype(np.int64)
    slices = split_slices(y, how, step)
    rows = {k: (v[:, None] * SLICE + np.arange(SLICE)).ravel() for k, v in slices.items()}
    parts = {k: {"y": y[r], "slice": r // SLICE} for k, r in rows.items()}
    for k in parts:
        parts[k]["x"] = np.empty((len(rows[k]), len(FEATURES)), np.float32)
    for j, f in enumerate(FEATURES):                      # one column at a time to save memory
        col = pq.read_table(path, columns=[f]).column(f).to_numpy()
        col = to_matrix(pd.DataFrame({f: col}), [f])[:, 0]
        tr = col[rows["train"]].astype(np.float64)
        mean, std = tr.mean(), tr.std() or 1.0
        for k in parts:
            parts[k]["x"][:, j] = np.clip((col[rows[k]] - mean) / std, -5, 5)
    for name in ("src", "dst"):
        col = pq.read_table(path, columns=[name]).column(name).to_numpy()
        for k in parts:
            parts[k][name] = col[rows[k]].astype(np.int64)
    return _mark_seen(parts)
