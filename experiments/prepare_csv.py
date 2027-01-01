"""Turn the raw NF-ToN-IoT-v2 CSV into a small parquet file to upload to Kaggle.

Keeps the 28 features, the attack name, and the two endpoints as
integer codes (the raw IP addresses are not written). Rows stay in file order.

  python prepare_csv.py <NF-ToN-IoT-v2.csv> <out.parquet>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.supervised import CLASSES, FEATURES  # noqa: E402


def main():
    src, dst = sys.argv[1], sys.argv[2]
    codes, writer, rows = {}, None, 0
    labels = {c: i for i, c in enumerate(CLASSES)}

    def encode(col):
        for v in col.unique():
            codes.setdefault(v, len(codes))
        return col.map(codes).to_numpy(np.int32)

    use = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Attack"] + FEATURES
    for df in pd.read_csv(src, usecols=use, chunksize=500_000):
        y = df["Attack"].map(labels)
        if y.isna().any():
            raise ValueError(f"unknown attack names: {df.loc[y.isna(), 'Attack'].unique()}")
        out = {f: df[f].to_numpy(np.float64) for f in FEATURES}
        out["src"] = encode(df["IPV4_SRC_ADDR"])
        out["dst"] = encode(df["IPV4_DST_ADDR"])
        out["y"] = y.to_numpy(np.int8)
        table = pa.table(out)
        writer = writer or pq.ParquetWriter(dst, table.schema, compression="zstd")
        writer.write_table(table)
        rows += len(df)
        print(f"{rows:,} rows", flush=True)
    writer.close()
    print(f"done: {rows:,} rows, {len(codes):,} endpoints -> {dst}")


if __name__ == "__main__":
    main()
