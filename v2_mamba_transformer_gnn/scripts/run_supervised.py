"""Train and evaluate one supervised model with one balancing arm.

  python -m scripts.run_supervised --model mamba --arm gan
models: mlp, mamba, transformer, vmamba, gnn, tcn
arms:   none (no balancing), weights (class-weighted loss),
        smote / gan (synthetic flows from scripts/make_synth.py)

Synthetic flows enter training only. For window models a copy of a real
window holding class k gets its class-k flows replaced by synthetic ones; for
the GNN a synthetic edge is added between the endpoints of a real class-k edge.
Writes results/supervised/<model>_<arm>_s<seed>.json and test-set class
probabilities under results/supervised/preds/.
"""
import argparse, time
import numpy as np, pandas as pd, torch
from src.models_sup import EGraphSAGE, FlowMLP, SeqClassifier, TCNClassifier, VisionMambaClassifier
from src.pipeline import DATA, RESULTS
from src.supervised import (CLASSES, FEATURES, F_DIM, N_CLASSES, class_weights, evaluate,
                            make_graphs, make_windows, out_dir, pool_path, save_json, train_model, SPLITS)

OUT = RESULTS / "supervised"
EPOCHS = {"mlp": 15, "gnn": 40, "mamba": 4, "transformer": 4, "vmamba": 4, "tcn": 4}
WINDOW_MODELS = ("mamba", "transformer", "vmamba", "tcn")


def build(model):
    if model == "mlp":
        return FlowMLP(F_DIM, N_CLASSES)
    if model == "gnn":
        return EGraphSAGE(F_DIM, N_CLASSES)
    if model == "vmamba":
        return VisionMambaClassifier(F_DIM, N_CLASSES)
    if model == "tcn":
        return TCNClassifier(F_DIM, N_CLASSES)
    return SeqClassifier(F_DIM, N_CLASSES, kind=model)


# ---------- augmentation with synthetic flows ----------

def augment_windows(X, Y, xs, ys, rng):
    newX, newY = [X], [Y]
    for k in np.unique(ys):
        pool = rng.permutation(np.flatnonzero((Y == k).any(1)))
        syn = xs[ys == k]
        used, i = 0, 0
        while used < len(syn) and len(pool):
            j = pool[i % len(pool)]; i += 1
            xw, yw = X[j].copy(), Y[j].copy()
            slots = np.flatnonzero(yw == k)[: len(syn) - used]
            xw[slots] = syn[used: used + len(slots)]
            used += len(slots)
            newX.append(xw[None]); newY.append(yw[None])
    return np.concatenate(newX), np.concatenate(newY)


def augment_graphs(graphs, xs, ys, rng):
    where = {}
    for gi, g in enumerate(graphs):
        for k in np.unique(ys):
            e = torch.nonzero(g["y"] == k).flatten().numpy()
            where.setdefault(k, []).extend((gi, int(j)) for j in e)
    extra = {gi: [] for gi in range(len(graphs))}
    for k in np.unique(ys):
        cand = where.get(k, [])
        if not cand:
            continue
        for row in xs[ys == k]:
            gi, j = cand[rng.integers(len(cand))]
            extra[gi].append((j, row, k))
    out = []
    for gi, g in enumerate(graphs):
        if not extra[gi]:
            out.append(g); continue
        j = torch.tensor([e[0] for e in extra[gi]])
        out.append({"src": torch.cat([g["src"], g["src"][j]]), "dst": torch.cat([g["dst"], g["dst"][j]]),
                    "x": torch.cat([g["x"], torch.from_numpy(np.stack([e[1] for e in extra[gi]]))]),
                    "y": torch.cat([g["y"], torch.tensor([e[2] for e in extra[gi]])]), "n": g["n"]})
    return out


# ---------- prediction: class probabilities per flow, aligned with df rows ----------

@torch.no_grad()
def predict(model, kind, df, bs=256):
    model.eval()
    probs = np.zeros((len(df), N_CLASSES), np.float32)
    if kind == "mlp":
        x = torch.from_numpy(df[FEATURES].to_numpy(np.float32))
        for i in range(0, len(x), 8192):
            probs[i:i + 8192] = torch.softmax(model(x[i:i + 8192]), -1).numpy()
    elif kind == "gnn":
        for g in make_graphs(df):
            probs[g["idx"]] = torch.softmax(model(g["src"], g["dst"], g["x"], g["n"]), -1).numpy()
    else:
        X, _, IDX = make_windows(df)
        for i in range(0, len(X), bs):
            x = torch.from_numpy(X[i:i + bs]); idx = IDX[i:i + bs]; v = torch.from_numpy(idx >= 0)
            p = torch.softmax(model(x, v), -1).numpy()
            probs[idx[idx >= 0]] = p[idx >= 0]
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["mlp", "mamba", "transformer", "vmamba", "gnn", "tcn"])
    ap.add_argument("--arm", default="none", choices=["none", "weights", "smote", "gan"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--quick", action="store_true", help="tiny smoke run")
    ap.add_argument("--split", default="random", choices=SPLITS)
    a = ap.parse_args()
    OUT = out_dir(a.split)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    epochs = a.epochs or EPOCHS[a.model]
    tag = f"{a.model}_{a.arm}_s{a.seed}" + ("_quick" if a.quick else "")
    log_lines = []

    def log(s):
        print(s, flush=True); log_lines.append(s)

    pool = pd.read_parquet(pool_path(a.split))
    split = {s: g.reset_index(drop=True) for s, g in pool.groupby("split")}
    if a.quick:
        for s in split:
            keep = split[s]["slice"].drop_duplicates().iloc[:3]
            split[s] = split[s][split[s]["slice"].isin(keep)].reset_index(drop=True)
    tr, va, te = split["train"], split["val"], split["test"]
    ytr_flow = tr["y"].to_numpy()

    xs = ys = None
    if a.arm in ("smote", "gan"):
        d = np.load(OUT / f"synth_{a.arm}.npz")
        xs, ys = d["x"], d["y"]
        if a.quick:
            sel = rng.permutation(len(xs))[:2000]; xs, ys = xs[sel], ys[sel]
    weight = class_weights(ytr_flow) if a.arm == "weights" else None

    model = build(a.model)
    t0 = time.time()

    if a.model == "mlp":
        x = tr[FEATURES].to_numpy(np.float32); y = ytr_flow.astype(np.int64)
        if xs is not None:
            x, y = np.r_[x, xs], np.r_[y, ys.astype(np.int64)]
        X, Y = torch.from_numpy(x), torch.from_numpy(y)

        def batches(ep):
            p = torch.randperm(len(X))
            for i in range(0, len(X), 1024):
                j = p[i:i + 1024]
                yield (X[j],), Y[j]
    elif a.model == "gnn":
        graphs = make_graphs(tr)
        if xs is not None:
            graphs = augment_graphs(graphs, xs, ys, rng)

        def batches(ep):
            for gi in rng.permutation(len(graphs)):
                g = graphs[gi]
                yield (g["src"], g["dst"], g["x"], g["n"]), g["y"]
    else:
        X, Y, _ = make_windows(tr)
        if xs is not None:
            X, Y = augment_windows(X, Y, xs, ys, rng)
        X, Y = torch.from_numpy(X), torch.from_numpy(Y)
        log(f"training windows: {len(X)}")

        def batches(ep):
            p = torch.randperm(len(X))
            for i in range(0, len(X), 64):
                j = p[i:i + 64]
                yield (X[j], Y[j] >= 0), Y[j]

    yva = va["y"].to_numpy()

    def val_fn(m):
        return evaluate(yva, predict(m, a.model, va).argmax(1))["macro_f1"]

    hist = train_model(model, batches, val_fn, epochs, weight=weight, log=log, seed=a.seed)
    train_sec = time.time() - t0

    t1 = time.time()
    pte = predict(model, a.model, te)
    infer_sec = time.time() - t1
    yte = te["y"].to_numpy()
    res = {
        "model": a.model, "arm": a.arm, "seed": a.seed, "epochs": epochs, "quick": a.quick,
        "params": sum(p.numel() for p in model.parameters()),
        "train_minutes": round(train_sec / 60, 1), "test_flows_per_s": round(len(te) / infer_sec),
        "n_synthetic": 0 if xs is None else int(len(xs)),
        "history": hist,
        "val": evaluate(yva, predict(model, a.model, va).argmax(1)),
        "test": evaluate(yte, pte.argmax(1)),
    }
    save_json(OUT / f"{tag}.json", res)
    (OUT / "preds").mkdir(exist_ok=True)
    np.savez_compressed(OUT / "preds" / f"{tag}.npz", probs=pte, y=yte, row_id=te["row_id"].to_numpy())
    t = res["test"]
    log(f"{tag}: test macro-F1 {t['macro_f1']:.4f}  rare recall {t['rare_macro_recall']:.4f}  "
        f"benign FPR {t['benign_fpr']:.4f}  ({res['train_minutes']} min)")


if __name__ == "__main__":
    main()
