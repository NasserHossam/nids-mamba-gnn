"""Train and evaluate one model on the GPU, with early stopping and resume.

Models, optimizers, class list and metrics come from src/.
A checkpoint is written after every epoch, so a run that is stopped by the time
limit continues where it left off.
"""
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.gan import CondTabularGAN, needed, smote
from src.models_sup import (DeepMLP, EGraphSAGE, FlowMLP, SeqClassifier, TCNClassifier,
                            VisionMambaClassifier)
from src.optim import make_ema, make_optimizer, make_scheduler
from src.supervised import F_DIM, L, N_CLASSES, class_weights, evaluate

warnings.filterwarnings("ignore", category=FutureWarning)   # noisy sklearn notice
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = ("mlp", "mlp_deep", "gnn", "tcn", "transformer", "mamba", "vmamba")
FLOW_MODELS = ("mlp", "mlp_deep")
BATCH = {"flow": 1024, "window": 64}                     # flows / windows per step
MAX_EPOCHS = {"mlp": 60, "mlp_deep": 60, "gnn": 120, "tcn": 40, "transformer": 40, "mamba": 40, "vmamba": 30}
PATIENCE = {"mlp": 8, "mlp_deep": 8, "gnn": 15, "tcn": 6, "transformer": 6, "mamba": 6, "vmamba": 5}
# a cosine schedule only means something if it finishes, so these runs have a fixed
# length and no early stop (the best epoch on validation is still the one kept)
COSINE_EPOCHS = {"mlp": 30, "mlp_deep": 30, "gnn": 60, "tcn": 15, "transformer": 15, "mamba": 15, "vmamba": 12}
SYNTH_TARGET = 20_000


def build(model):
    if model == "mlp":
        return FlowMLP(F_DIM, N_CLASSES)
    if model == "mlp_deep":
        return DeepMLP(F_DIM, N_CLASSES)
    if model == "gnn":
        return EGraphSAGE(F_DIM, N_CLASSES)
    if model == "tcn":
        return TCNClassifier(F_DIM, N_CLASSES)
    if model == "vmamba":
        return VisionMambaClassifier(F_DIM, N_CLASSES)
    # "parallel" gives the same numbers as the step-by-step scan and is much faster on a GPU
    return SeqClassifier(F_DIM, N_CLASSES, kind=model, scan="parallel")


# ---------- views of a data part ----------

def windows(part):
    """Row positions of per-host windows of L flows inside each slice, -1 = padding."""
    host = pd.factorize(part["slice"] * 10_000_000 + part["src"])[0]
    order = np.argsort(host, kind="stable")              # rows are already in time order
    host = host[order]
    n = len(host)
    starts = np.flatnonzero(np.r_[True, host[1:] != host[:-1]])
    pos = (np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n]))) % L
    win = np.cumsum(pos == 0) - 1
    idx = np.full((int(win[-1]) + 1, L), -1, dtype=np.int64)
    idx[win, pos] = order
    return idx


def graphs(part):
    """One directed graph per slice: endpoints are nodes, flows are edges."""
    cuts = np.flatnonzero(np.r_[True, part["slice"][1:] != part["slice"][:-1], True])
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        nodes, inv = np.unique(np.r_[part["src"][a:b], part["dst"][a:b]], return_inverse=True)
        out.append({"src": torch.from_numpy(inv[: b - a].astype(np.int64)),
                    "dst": torch.from_numpy(inv[b - a:].astype(np.int64)),
                    "rows": np.arange(a, b), "n": len(nodes)})
    return out


# ---------- synthetic flows (training only) ----------

def synthetic(part, arm, cache):
    path = cache / f"synth_{arm}.npz"
    if path.exists():
        d = np.load(path)
        return d["x"], d["y"]
    x, y = part["x"], part["y"]
    attack = list(range(1, N_CLASSES))
    need = {k: n for k, n in needed(y, attack, SYNTH_TARGET).items() if n}
    if not need:
        return np.zeros((0, F_DIM), np.float32), np.zeros(0, np.int64)
    if arm == "gan":
        # fitted on at most 100k flows per attack class, which is plenty and keeps memory low
        rng = np.random.default_rng(11)
        keep = np.concatenate([rng.permutation(np.flatnonzero(y == k))[:100_000] for k in attack])
        gan = CondTabularGAN(N_CLASSES).fit(x[keep], y[keep], attack)
        made = {k: gan.sample(k, n) for k, n in need.items()}
    else:
        made = {k: smote(x[y == k], n, seed=11 + k) for k, n in need.items()}
    xs = np.concatenate(list(made.values()))
    ys = np.concatenate([np.full(len(v), k) for k, v in made.items()]).astype(np.int64)
    tmp = cache / f"tmp{os.getpid()}.npz"                  # two GPUs may write the same file
    np.savez_compressed(tmp, x=xs, y=ys)
    os.replace(tmp, path)
    return xs, ys


def augment_windows(idx, y, first_new, ys, rng):
    """Copies of real windows where class-k flows are swapped for synthetic ones."""
    lab = np.where(idx >= 0, y[np.maximum(idx, 0)], -1)
    extra = []
    for k in np.unique(ys):
        pool = rng.permutation(np.flatnonzero((lab == k).any(1)))
        syn = first_new + np.flatnonzero(ys == k)
        used = i = 0
        while used < len(syn) and len(pool):
            j = pool[i % len(pool)]
            i += 1
            row = idx[j].copy()
            slots = np.flatnonzero(lab[j] == k)[: len(syn) - used]
            row[slots] = syn[used: used + len(slots)]
            used += len(slots)
            extra.append(row)
    return np.concatenate([idx, np.stack(extra)]) if extra else idx


def augment_graphs(gs, y, first_new, ys, rng):
    """Add each synthetic flow as an edge between the endpoints of a real edge of its class."""
    owner = np.concatenate([np.full(len(g["rows"]), i) for i, g in enumerate(gs)])
    offset = np.concatenate([np.arange(len(g["rows"])) for g in gs])
    extra = [[] for _ in gs]
    for k in np.unique(ys):
        cand = np.flatnonzero(y[: first_new] == k)
        if len(cand):
            for r, c in zip(first_new + np.flatnonzero(ys == k), rng.choice(cand, int((ys == k).sum()))):
                extra[owner[c]].append((offset[c], r))
    for g, add in zip(gs, extra):
        if add:
            j = torch.tensor([a[0] for a in add])
            g["src"] = torch.cat([g["src"], g["src"][j]])
            g["dst"] = torch.cat([g["dst"], g["dst"][j]])
            g["rows"] = np.r_[g["rows"], [a[1] for a in add]]
    return gs


class View:
    """A data part arranged the way one model reads it, with tensors on DEVICE."""

    def __init__(self, model, part, xs=None, ys=None, rng=None):
        x, y = part["x"], part["y"]
        n = len(y)
        if xs is not None and len(xs):
            x, y = np.concatenate([x, xs]), np.concatenate([y, ys])
        self.kind, self.n = model, n
        self.x = torch.tensor(x, device=DEVICE)
        self.y = torch.tensor(y, device=DEVICE)
        if model in FLOW_MODELS:
            self.items = torch.arange(len(y), device=DEVICE)
            self.batch = BATCH["flow"]
        elif model == "gnn":
            gs = graphs(part)
            if len(y) > n:
                gs = augment_graphs(gs, y, n, ys, rng)
            self.items = [{"src": g["src"].to(DEVICE), "dst": g["dst"].to(DEVICE),
                           "rows": torch.from_numpy(g["rows"]).to(DEVICE), "n": g["n"]} for g in gs]
            self.batch = 1
        else:
            idx = windows(part)
            if len(y) > n:
                idx = augment_windows(idx, y, n, ys, rng)
            self.items = torch.from_numpy(idx).to(DEVICE)
            self.batch = BATCH["window"]

    def steps(self):
        return -(-len(self.items) // self.batch)

    def forward(self, model, sel):
        """(logits, flow rows) for the selected items."""
        if self.kind == "gnn":
            g = self.items[sel]
            return model(g["src"], g["dst"], self.x[g["rows"]], g["n"]), g["rows"]
        if self.kind in FLOW_MODELS:
            rows = self.items[sel]
            return model(self.x[rows]), rows
        idx = self.items[sel]
        valid = idx >= 0
        logits = model(self.x[idx.clamp(min=0)] * valid.unsqueeze(-1), valid)
        return logits[valid], idx[valid]

    def batches(self, rng=None):
        n = len(self.items)
        if self.kind == "gnn":
            yield from (rng.permutation(n) if rng is not None else range(n))
            return
        order = (torch.from_numpy(rng.permutation(n)).to(DEVICE) if rng is not None
                 else torch.arange(n, device=DEVICE))
        bs = self.batch if rng is not None else self.batch * 4
        for i in range(0, n, bs):
            yield order[i:i + bs]


@torch.no_grad()
def predict(model, view):
    model.eval()
    out = torch.zeros(view.n, dtype=torch.long, device=DEVICE)
    for sel in view.batches():
        logits, rows = view.forward(model, sel)
        keep = rows < view.n
        out[rows[keep]] = logits[keep].argmax(-1)
    return out.cpu().numpy()


# ---------- one run ----------

def tag_of(cfg):
    t = f"{cfg['data']}_{cfg['split']}_{cfg['model']}_{cfg['arm']}_{cfg['optimizer']}_{cfg['scheduler']}"
    return t + f"_s{cfg['seed']}"


def run(cfg, parts, out, deadline=None):
    """cfg: model, arm, optimizer, scheduler, seed, data, split, and optionally
    epochs, patience, ema, label_smoothing. Returns the result dict, or None if
    the run had to stop at the deadline (call again to continue)."""
    out = Path(out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    tag = tag_of(cfg)
    done = out / f"{tag}.json"
    if done.exists():
        return json.loads(done.read_text())
    model_name, arm, seed = cfg["model"], cfg["arm"], cfg["seed"]
    epochs = cfg.get("epochs") or MAX_EPOCHS[model_name]
    patience = cfg.get("patience") or PATIENCE[model_name]
    if cfg["scheduler"] == "cosine":
        epochs = cfg.get("epochs") or COSINE_EPOCHS[model_name]
        patience = epochs
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    xs = ys = None
    if arm in ("smote", "gan"):
        cache = out / f"synth_{cfg['data']}_{cfg['split']}"
        cache.mkdir(exist_ok=True)
        xs, ys = synthetic(parts["train"], arm, cache)
    tr = View(model_name, parts["train"], xs, ys, rng)
    va = View(model_name, parts["val"])
    weight = class_weights(parts["train"]["y"]).to(DEVICE) if arm == "weights" else None

    torch.manual_seed(seed)
    model = build(model_name).to(DEVICE)
    opt = make_optimizer(cfg["optimizer"], model.parameters())
    sched = make_scheduler(cfg["scheduler"], opt, epochs * tr.steps())
    avg = make_ema(model, cfg["ema"]) if cfg.get("ema") else None
    final = avg.module if avg is not None else model
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.get("label_smoothing", 0.0))

    ck = out / "ckpt" / f"{tag}.pt"
    start, best, best_epoch, best_state, hist = 0, -1.0, -1, None, []
    if ck.exists():
        s = torch.load(ck, map_location=DEVICE, weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        if sched is not None:
            sched.load_state_dict(s["sched"])
        if avg is not None:
            avg.load_state_dict(s["avg"])
        start, best, best_epoch, best_state, hist = (s["epoch"], s["best"], s["best_epoch"],
                                                     s["best_state"], s["hist"])
        print(f"{tag}: resuming after epoch {start}", flush=True)

    for ep in range(start, epochs):
        if best_epoch >= 0 and ep - 1 - best_epoch >= patience:
            break
        if deadline and hist and time.time() + 1.2 * hist[-1]["sec"] > deadline:
            return None
        t0, total, nb = time.time(), 0.0, 0
        torch.manual_seed(seed * 1000 + ep)              # same dropout after a resume
        model.train()
        for sel in tr.batches(np.random.default_rng([seed, ep])):
            opt.zero_grad()
            logits, rows = tr.forward(model, sel)
            loss = loss_fn(logits, tr.y[rows])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            if avg is not None:
                avg.update_parameters(model)
            total += loss.detach()
            nb += 1
        f1 = evaluate(parts["val"]["y"], predict(final, va))["macro_f1"]
        hist.append({"epoch": ep, "loss": float(total) / max(nb, 1), "val_macro_f1": f1,
                     "sec": time.time() - t0})
        print(f"{tag} epoch {ep + 1}/{epochs}: loss {hist[-1]['loss']:.4f}  val macro-F1 {f1:.4f}  "
              f"({hist[-1]['sec']:.0f}s)", flush=True)
        if f1 > best:
            best, best_epoch = f1, ep
            best_state = {k: v.detach().clone() for k, v in final.state_dict().items()}
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict() if sched is not None else None,
                    "avg": avg.state_dict() if avg is not None else None, "epoch": ep + 1, "best": best,
                    "best_epoch": best_epoch, "best_state": best_state, "hist": hist}, ck)

    model.load_state_dict(best_state)
    te = parts["test"]
    pred = predict(model, View(model_name, te))
    new = ~te["seen"]
    res = dict(cfg, epochs_run=len(hist), max_epochs=epochs, best_epoch=best_epoch + 1,
               stopped_early=len(hist) < epochs,
               train_minutes=round(sum(h["sec"] for h in hist) / 60, 1),
               n_train=len(parts["train"]["y"]), n_synthetic=0 if xs is None else int(len(xs)),
               history=hist, val=evaluate(parts["val"]["y"], predict(model, va)),
               test=evaluate(te["y"], pred),
               test_unseen=evaluate(te["y"][new], pred[new]),
               share_test_seen_in_train=float(te["seen"].mean()))
    torch.save(best_state, out / "ckpt" / f"{tag}_best.pt")
    done.write_text(json.dumps(res, indent=2))
    ck.unlink()
    return res
