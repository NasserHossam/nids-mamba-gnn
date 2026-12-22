"""Build the labelled pool for supervised training (Edition 3, option B).

Train and val splits are 100% benign, so labelled attacks come only from the
tune and test splits (rows 7.76M to 16.9M of NF-ToN-IoT-v2). That range is cut
into consecutive slices of SLICE flows. Slices are picked so every class
appears in several of them, then whole slices go to train / val / test. All
four models (sequence, image, graph, flow baseline) use exactly the same flows.

Writes data/processed/pool.parquet and results/supervised/pool_summary.json.
"""
import argparse, json
import numpy as np, pandas as pd, pyarrow.parquet as pq
from src.features import ClippedScaler, to_matrix
from src.pipeline import DATA, RESULTS
from src.supervised import CLASSES, FEATURES, SLICE, SPLITS, out_dir, pool_path

PER_CLASS = 8            # slices sampled per class (more for none: union is deduped)
SEED = 11
OUT = RESULTS / "supervised"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="random", choices=SPLITS,
                    help="random: slices shuffled within each class group; time: earliest 70%% of "
                         "each group's slices train, next 15%% val, latest 15%% test")
    a = ap.parse_args()
    out_dir_ = out_dir(a.split)
    out_dir_.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    meta = pd.concat([pd.read_parquet(DATA / f"{s}.parquet", columns=["row_id", "Attack"])
                      for s in ("tune", "test")], ignore_index=True)
    meta = meta.sort_values("row_id", ignore_index=True)
    meta["slice"] = np.arange(len(meta)) // SLICE
    meta["Attack"] = meta["Attack"].astype(str)

    counts = meta.groupby(["slice", "Attack"]).size().unstack(fill_value=0)
    full = counts.sum(1) == SLICE
    counts = counts[full]
    total = counts.sum(0)
    rarest_first = total.sort_values().index.tolist()

    chosen = set()
    for c in rarest_first:
        cand = counts.index[counts[c] > 0].to_numpy()
        take = rng.choice(cand, min(PER_CLASS, len(cand)), replace=False)
        chosen.update(take.tolist())
    chosen = np.array(sorted(chosen))

    # stratify slices by the rarest class they contain, then 70 / 15 / 15
    sub = counts.loc[chosen]
    group = sub.apply(lambda r: next(c for c in rarest_first if r[c] > 0), axis=1)
    split = {}
    for g, ids in group.groupby(group):
        n = len(ids)
        n_te = max(1, round(0.15 * n)) if n >= 3 else 0
        n_va = max(1, round(0.15 * n)) if n >= 3 else 0
        if a.split == "time":                      # slice ids grow with row order = time
            ids = np.sort(ids.index.to_numpy())[::-1]   # latest first -> test, then val
        else:
            ids = rng.permutation(ids.index.to_numpy())
        for i, s in enumerate(ids):
            split[s] = "test" if i < n_te else "val" if i < n_te + n_va else "train"

    keep = meta[meta["slice"].isin(chosen)]
    row_split = keep.set_index("row_id")["slice"].map(split)
    row_slice = keep.set_index("row_id")["slice"]

    cols = ["row_id", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Attack"] + FEATURES
    parts = []
    want = set(keep["row_id"].to_numpy().tolist())
    lo, hi = keep["row_id"].min(), keep["row_id"].max()
    for s in ("tune", "test"):
        for b in pq.ParquetFile(DATA / f"{s}.parquet").iter_batches(batch_size=500_000, columns=cols):
            df = b.to_pandas()
            df = df[(df["row_id"] >= lo) & (df["row_id"] <= hi)]
            df = df[df["row_id"].isin(want)]
            if len(df):
                parts.append(df)
    df = pd.concat(parts, ignore_index=True).sort_values("row_id", ignore_index=True)
    df["slice"] = df["row_id"].map(row_slice).astype(np.int32)
    df["split"] = df["row_id"].map(row_split)
    df["y"] = df["Attack"].astype(str).map({c: i for i, c in enumerate(CLASSES)}).astype(np.int8)

    x = to_matrix(df, FEATURES)
    scaler = ClippedScaler().fit(x[df["split"].to_numpy() == "train"])
    xs = scaler.transform(x).astype(np.float32)
    out = pd.DataFrame(xs, columns=FEATURES)
    for c in ("row_id", "slice", "split", "y", "IPV4_SRC_ADDR", "IPV4_DST_ADDR"):
        out[c] = df[c].to_numpy()
    out["IPV4_SRC_ADDR"] = out["IPV4_SRC_ADDR"].astype(str)
    out["IPV4_DST_ADDR"] = out["IPV4_DST_ADDR"].astype(str)
    out["split"] = out["split"].astype(str)
    out.to_parquet(pool_path(a.split), index=False)

    summary = {
        "slice_size": SLICE, "slices": {k: int(v) for k, v in pd.Series(split).value_counts().items()},
        "flows_per_class": {sp: {CLASSES[k]: int(v) for k, v in g["y"].value_counts().sort_index().items()}
                            for sp, g in out.groupby("split")},
    }
    (out_dir_ / "pool_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
