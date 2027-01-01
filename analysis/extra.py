"""Extra results read from the run files: per-class scores on unseen and later traffic, weighted F1."""
import json

import pandas as pd

from common import CLASSES, RESULTS

# a resumed Kaggle session saves earlier runs again, so each run is read once, by file name
FILES = {p.name: p for p in sorted(RESULTS.glob("runs/*.json"))}
RUNS = []
for path in FILES.values():
    d = json.loads(path.read_text())
    if d["model"] == "mlp_deep":
        d["model"] = "mlp_deep" if d["optimizer"] == "radam" else "mlp_deep_sgd"
    RUNS.append(d)


def pick(model, split="random", arm="none"):
    out = [d for d in RUNS if d["model"] == model and d["split"] == split and d["arm"] == arm]
    return sorted(out, key=lambda d: d["seed"])


def cls(model, metric="f1", part="test", split="random", arm="none"):
    """Per-class metric, mean over seeds, classes in the standard order."""
    return pd.DataFrame([{c: d[part]["per_class"][c][metric] for c in CLASSES}
                         for d in pick(model, split, arm)]).mean()[CLASSES]


def score(model, key="weighted_f1", part="test", split="random", arm="none"):
    runs = pick(model, split, arm)
    return sum(d[part][key] for d in runs) / len(runs)


def support(part="test", split="random"):
    d = pick("mlp", split)[0]
    return {c: d[part]["per_class"][c]["support"] for c in CLASSES}
