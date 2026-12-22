"""Collect every supervised run into results/supervised/summary.csv.
Metrics are recomputed from the saved test predictions, so all runs use the same
definitions. Optional fusion: --fuse model_arm,model_arm,... averages their
class probabilities (same test flows, same order)."""
import argparse, json
import numpy as np, pandas as pd
from src.pipeline import RESULTS
from src.supervised import CLASSES, SPLITS, evaluate, out_dir

OUT = RESULTS / "supervised"


def row(name, probs, y, extra=None):
    m = evaluate(y, probs.argmax(1))
    r = {"run": name, "macro_f1": m["macro_f1"], "rare_recall": m["rare_macro_recall"],
         "benign_fpr": m["benign_fpr"], "attack_recall": m["attack_recall_binary"],
         "accuracy": m["accuracy"], "weighted_f1": m["weighted_f1"]}
    r.update({f"recall_{c}": v["recall"] for c, v in m["per_class"].items()})
    r.update(extra or {})
    return r


def seed_table():
    """Mean and std of test metrics over every seed of each model_arm."""
    recs = []
    for f in (OUT / "preds").glob("*_s*.npz"):
        if f.stem.endswith("_quick"):
            continue
        name, seed = f.stem.rsplit("_s", 1)
        d = np.load(f)
        m = evaluate(d["y"], d["probs"].argmax(1))
        recs.append({"run": name, "seed": int(seed), "macro_f1": m["macro_f1"],
                     "rare_recall": m["rare_macro_recall"], "benign_fpr": m["benign_fpr"]})
    if not recs:
        return None
    t = pd.DataFrame(recs)
    g = t.groupby("run").agg(n=("seed", "size"), macro_f1=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                             rare_recall=("rare_recall", "mean"), rare_recall_std=("rare_recall", "std"),
                             benign_fpr=("benign_fpr", "mean"), benign_fpr_std=("benign_fpr", "std"))
    g = g[g.n > 1]
    return g.sort_values("macro_f1", ascending=False) if len(g) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuse", action="append", default=[])
    ap.add_argument("--split", default="random", choices=SPLITS)
    a = ap.parse_args()
    global OUT
    OUT = out_dir(a.split)
    rows, preds = [], {}
    for f in sorted((OUT / "preds").glob("*_s11.npz")):
        name = f.stem[:-4]
        d = np.load(f)
        preds[name] = d
        meta = json.loads((OUT / f"{f.stem}.json").read_text())
        rows.append(row(name, d["probs"], d["y"], {"train_min": meta["train_minutes"],
                                                    "test_flows_per_s": meta["test_flows_per_s"],
                                                    "params": meta["params"]}))
    for spec in a.fuse:
        names = spec.split(",")
        ys = [preds[n]["row_id"] for n in names]
        assert all((y == ys[0]).all() for y in ys), "runs are not aligned"
        p = np.mean([preds[n]["probs"] for n in names], 0)
        rows.append(row("fusion:" + "+".join(names), p, preds[names[0]]["y"]))
    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    df.to_csv(OUT / "summary.csv", index=False)
    seeds = seed_table()
    if seeds is not None:
        seeds.to_csv(OUT / "summary_seeds.csv")
        with pd.option_context("display.width", 200, "display.precision", 3):
            print("mean +- std over seeds (runs with more than one seed)")
            print(seeds.to_string()); print()
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.precision", 3):
        print(df[["run", "macro_f1", "rare_recall", "benign_fpr", "attack_recall", "train_min"]
                 if "train_min" in df else ["run", "macro_f1", "rare_recall", "benign_fpr"]].to_string(index=False))
        print()
        print(df[["run"] + [f"recall_{c}" for c in CLASSES if f"recall_{c}" in df]].to_string(index=False))


if __name__ == "__main__":
    main()
