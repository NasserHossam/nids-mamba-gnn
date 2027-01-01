"""Shared pieces for the supervised (option B) experiments: class list, the three
data views built from the labelled pool, metrics and the training loop."""
import json, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import f1_score, precision_recall_fscore_support
from src.optim import make_ema, make_optimizer, make_scheduler

CLASSES = ["Benign", "scanning", "password", "injection", "ddos", "dos", "xss",
           "mitm", "backdoor", "ransomware"]
N_CLASSES = len(CLASSES)
RARE = ("injection", "mitm", "backdoor", "ransomware")   # the classes the GAN tops up
SLICE = 5000
L = 16
FEATURES = ['L4_DST_PORT', 'PROTOCOL', 'L7_PROTO', 'IN_BYTES', 'IN_PKTS', 'OUT_BYTES', 'OUT_PKTS',
            'TCP_FLAGS', 'CLIENT_TCP_FLAGS', 'SERVER_TCP_FLAGS', 'FLOW_DURATION_MILLISECONDS',
            'MIN_TTL', 'MAX_TTL', 'LONGEST_FLOW_PKT', 'SHORTEST_FLOW_PKT', 'MIN_IP_PKT_LEN',
            'MAX_IP_PKT_LEN', 'SRC_TO_DST_SECOND_BYTES', 'DST_TO_SRC_SECOND_BYTES',
            'SRC_TO_DST_AVG_THROUGHPUT', 'DST_TO_SRC_AVG_THROUGHPUT', 'NUM_PKTS_UP_TO_128_BYTES',
            'NUM_PKTS_128_TO_256_BYTES', 'TCP_WIN_MAX_IN', 'TCP_WIN_MAX_OUT', 'DNS_QUERY_ID',
            'DNS_QUERY_TYPE', 'DNS_TTL_ANSWER']           # NetFlow v2 features (28 columns)
F_DIM = len(FEATURES)
SPLITS = ("random", "time")   # how pool slices are assigned to train / val / test


def pool_path(split="random"):
    from src.pipeline import DATA
    return DATA / ("pool.parquet" if split == "random" else f"pool_{split}.parquet")


def out_dir(split="random"):
    from src.pipeline import RESULTS
    return RESULTS / ("supervised" if split == "random" else f"supervised_{split}")


# ---------- sequence / image view ----------

def make_windows(df):
    """Per-host windows of L flows inside each slice, in row order.
    Returns X (n, L, F) float32, Y (n, L) int64 with -1 on padding, and
    IDX (n, L) int64 positions into df (-1 on padding)."""
    df = df.reset_index(drop=True)
    host = pd.factorize(df["slice"].astype(str) + "|" + df["IPV4_SRC_ADDR"])[0]
    order = np.lexsort((df["row_id"].to_numpy(), host))
    host = host[order]
    n = len(host)
    starts = np.flatnonzero(np.r_[True, host[1:] != host[:-1]])
    k = np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n]))
    pos = k % L
    win = np.cumsum(pos == 0) - 1
    nw = int(win[-1]) + 1
    IDX = np.full((nw, L), -1, dtype=np.int64)
    IDX[win, pos] = order
    x = df[FEATURES].to_numpy(np.float32)
    y = df["y"].to_numpy(np.int64)
    valid = IDX >= 0
    X = np.zeros((nw, L, F_DIM), np.float32)
    X[valid] = x[IDX[valid]]
    Y = np.full((nw, L), -1, np.int64)
    Y[valid] = y[IDX[valid]]
    return X, Y, IDX


# ---------- graph view ----------

def make_graphs(df):
    """One directed graph per slice: IP endpoints are nodes, flows are edges.
    Returns a list of dicts with src, dst (edge endpoints), x (edge features),
    y (edge labels), n (node count) and idx (positions into df)."""
    df = df.reset_index(drop=True)
    out = []
    for _, g in df.groupby("slice", sort=True):
        nodes, inv = np.unique(np.r_[g["IPV4_SRC_ADDR"].to_numpy(), g["IPV4_DST_ADDR"].to_numpy()],
                               return_inverse=True)
        m = len(g)
        out.append({"src": torch.from_numpy(inv[:m].astype(np.int64)),
                    "dst": torch.from_numpy(inv[m:].astype(np.int64)),
                    "x": torch.from_numpy(g[FEATURES].to_numpy(np.float32)),
                    "y": torch.from_numpy(g["y"].to_numpy(np.int64)),
                    "n": len(nodes), "idx": g.index.to_numpy()})
    return out


# ---------- metrics ----------

def evaluate(y_true, y_pred):
    present = sorted(set(np.unique(y_true).tolist()))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=present, zero_division=0)
    benign = y_true == 0
    rare = [CLASSES.index(c) for c in RARE if CLASSES.index(c) in present]
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)),
        "accuracy": float((y_true == y_pred).mean()),
        "benign_fpr": float((y_pred[benign] != 0).mean()) if benign.any() else None,
        "attack_recall_binary": float((y_pred[~benign] != 0).mean()) if (~benign).any() else None,
        "rare_macro_recall": float(np.mean([r[present.index(c)] for c in rare])) if rare else None,
        "per_class": {CLASSES[c]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                   "support": int(s[i])} for i, c in enumerate(present)},
    }


def class_weights(y):
    cnt = np.bincount(y[y >= 0], minlength=N_CLASSES).astype(float)
    w = np.where(cnt > 0, 1.0 / np.sqrt(np.maximum(cnt, 1)), 0.0)
    return torch.tensor(w / w[cnt > 0].mean(), dtype=torch.float32)


# ---------- training loop ----------

def train_model(model, batches_fn, val_fn, epochs, lr=None, weight=None, log=print, seed=11,
                optimizer="adamw", scheduler="none", steps_per_epoch=None, weight_decay=1e-4,
                label_smoothing=0.0, ema=0.0):
    """batches_fn(epoch) yields (inputs_tuple, targets); targets use -1 for ignore.
    val_fn(model) returns validation macro-F1. Keeps the best epoch.
    The defaults (AdamW at 2e-3, constant lr) are the setup of the reported results.
    steps_per_epoch is needed by the schedulers. ema > 0 validates and keeps a
    moving average of the weights with that decay."""
    torch.manual_seed(seed)
    opt = make_optimizer(optimizer, model.parameters(), lr, weight_decay)
    if scheduler != "none" and not steps_per_epoch:
        raise ValueError("a scheduler needs steps_per_epoch")
    sched = make_scheduler(scheduler, opt, epochs * (steps_per_epoch or 0))
    avg = make_ema(model, ema) if ema > 0 else None
    final = avg.module if avg is not None else model       # the weights we validate and keep
    loss_fn = nn.CrossEntropyLoss(weight=weight, ignore_index=-1, label_smoothing=label_smoothing)
    best, best_state, hist = -1.0, None, []
    for ep in range(epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for inputs, target in batches_fn(ep):
            opt.zero_grad()
            logits = model(*inputs)
            loss = loss_fn(logits.reshape(-1, N_CLASSES), target.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            if avg is not None:
                avg.update_parameters(model)
            tot += loss.item(); nb += 1
        vf1 = val_fn(final)
        hist.append({"epoch": ep, "loss": tot / max(nb, 1), "val_macro_f1": vf1, "sec": time.time() - t0})
        log(f"epoch {ep}: loss {tot / max(nb, 1):.4f}  val macro-F1 {vf1:.4f}  ({time.time() - t0:.0f}s)")
        if vf1 > best:
            best, best_state = vf1, {k: v.clone() for k, v in final.state_dict().items()}
    model.load_state_dict(best_state)
    return hist


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
