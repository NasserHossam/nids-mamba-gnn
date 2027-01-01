"""Results and statistics shared by the figure scripts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIG = ROOT / "figures"

S = pd.read_csv(RESULTS / "summary.csv")
P = pd.read_csv(RESULTS / "per_class_f1.csv")

# "mlp_deep" is the deeper MLP with the corrected optimizer; the first run is kept for the ablation
for df in (S, P):
    df["model"] = df["model"].replace({"mlp_deep": "mlp_deep_sgd", "mlp_deep_radam": "mlp_deep"})

MODELS = ["mlp", "mlp_deep", "gnn", "tcn", "transformer", "mamba", "vmamba"]
CONTEXT = ["gnn", "tcn", "transformer", "mamba", "vmamba"]
FOUR = ["mlp", "transformer", "mamba", "vmamba"]          # class weights with three seeds
NAME = {"mlp": "MLP (baseline)", "mlp_deep": "Deeper MLP", "gnn": "E-GraphSAGE", "tcn": "TCN",
        "transformer": "Transformer", "mamba": "Mamba", "vmamba": "Vision Mamba"}
CLASSES = ["Benign", "scanning", "password", "injection", "ddos", "dos", "xss", "mitm", "backdoor", "ransomware"]
COUNTS = dict(zip(CLASSES, [6099469, 3781419, 1153323, 684465, 2026234, 712609, 2455020, 7723, 16809, 3425]))
SPLIT = {"train": [4278623, 2626470, 803349, 461295, 1397245, 503056, 1772674, 5096, 9681, 2511],
         "val": [913626, 600997, 175223, 87070, 322889, 108302, 329187, 1046, 1618, 42],
         "test": [906971, 553952, 174751, 136100, 306100, 101251, 353159, 1578, 5510, 628]}
PARAMS = {"mlp": 21514, "mlp_deep": 116426, "gnn": 34506, "tcn": 76746, "transformer": 106826,
          "mamba": 133386, "vmamba": 133578}
INPUT = {"mlp": "one flow", "mlp_deep": "one flow", "gnn": "graph of 5,000 flows", "tcn": "16 flows of a host",
         "transformer": "16 flows of a host", "mamba": "16 flows of a host", "vmamba": "16 x 28 image"}

def runs(model, split="random", arm="none", df=S):
    d = df[(df.model == model) & (df.split == split) & (df.arm == arm)]
    return d.sort_values("seed")


def mean(model, col="test_macro_f1", split="random", arm="none"):
    return float(runs(model, split, arm)[col].mean())


def sd(model, col="test_macro_f1", split="random", arm="none"):
    d = runs(model, split, arm)[col]
    return float(d.std()) if len(d) > 1 else None


def ms(model, col="test_macro_f1", split="random", arm="none", digits=3):
    s = sd(model, col, split, arm)
    m = f"{mean(model, col, split, arm):.{digits}f}"
    return m if s is None else f"{m} ± {s:.{digits}f}"


def pct(model, col, split="random", arm="none"):
    return f"{100 * mean(model, col, split, arm):.1f}"


def welch(model, arm, col="test_macro_f1", level=0.90):
    """Gap to the MLP baseline (no balancing) with a Welch interval."""
    a, b = runs(model, "random", arm)[col].to_numpy(), runs("mlp")[col].to_numpy()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    gap, se = a.mean() - b.mean(), np.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = stats.t.ppf(0.5 + level / 2, dof) * se
    return float(gap), float(gap - h), float(gap + h)


def history(model, arm="none", split="random", seed=11, optimizer="*"):
    for p in (RESULTS / "runs").glob(f"full_{split}_{model}_{arm}_{optimizer}_*_s{seed}.json"):
        return json.loads(p.read_text())["history"]
    raise FileNotFoundError((model, arm, split, seed))


def tuning(model):
    return pd.read_csv(RESULTS / "tuning" / f"tuning_{model}.csv")


def per_class(model, arm="none", split="random"):
    return runs(model, split, arm, P)[CLASSES].mean()


N_TEST = sum(SPLIT["test"])
SHARE_SEEN = 0.8325433070866142          # test flows whose 28 prepared features occur in training
