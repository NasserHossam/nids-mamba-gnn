"""The three stages of the experiments.

  test  one epoch of every model, to check the code and measure the speed
  tune  seven optimizers x {constant, cosine} on every 10th slice, picked on validation
  full  the chosen setup of every model on all 16.9M flows (42 runs by default)

With two GPUs (Kaggle "T4 x2") one process runs per GPU and they share the list
of runs.

  python run.py tune --flows flows.parquet --out results
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent)]

import pandas as pd  # noqa: E402
import torch  # noqa: E402

import train  # noqa: E402
from data import load_full  # noqa: E402
from src.optim import OPTIMIZERS  # noqa: E402


# the full stage: (split, balancing arm, seed), most important first
PLAN = [("random", "none", 11), ("time", "none", 11), ("random", "none", 12), ("random", "none", 13),
        ("random", "weights", 11), ("random", "gan", 11)]


def base(model, data, split="random", arm="none", optimizer="adamw", scheduler="none", seed=11, **kw):
    return dict(model=model, data=data, split=split, arm=arm, optimizer=optimizer,
                scheduler=scheduler, seed=seed, **kw)


def jobs(a, out):
    """The runs of a stage, in order: (slice step, settings)."""
    if a.stage == "test":
        return [(a.test_step, base(m, f"step{a.test_step}", epochs=1)) for m in a.models]
    if a.stage == "tune":
        return [(a.tune_step, base(m, f"step{a.tune_step}", optimizer=o, scheduler=s, epochs=a.epochs))
                for m in a.models for o in a.optimizers for s in ("none", "cosine")]
    best_path = Path(a.best) if a.best else out / "best.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else {}
    if not best:
        print("no best.json: using AdamW with a constant learning rate for every model", flush=True)
    plan = PLAN
    if a.splits or a.arms or a.seeds:
        plan = [(sp, arm, seed) for sp in a.splits or ["random"] for seed in a.seeds or [11]
                for arm in a.arms or ["none"]]
    return [(a.step, base(m, "full", sp, arm, seed=seed, epochs=a.epochs, **best.get(m, {})))
            for sp, arm, seed in plan for m in a.models]


def work(a, out, deadline):
    """Take runs from the list that no other process has taken, until time is up."""
    folder = out / a.stage
    (out / "locks").mkdir(parents=True, exist_ok=True)
    loaded, parts = None, None
    for step, cfg in jobs(a, out):
        tag = train.tag_of(cfg)
        if (folder / f"{tag}.json").exists():
            continue
        try:
            (out / "locks" / f"{a.stage}_{tag}").open("x").close()
        except FileExistsError:
            continue
        if loaded != (cfg["split"], step):
            parts, t0 = None, time.time()
            parts, loaded = load_full(a.flows, how=cfg["split"], step=step), (cfg["split"], step)
            print(f"loaded {cfg['split']} split, every {step} slice(s), in {time.time() - t0:.0f}s: "
                  f"{ {k: len(v['y']) for k, v in parts.items()} }", flush=True)
        r = train.run(cfg, parts, folder, deadline)
        if r is None:
            print("time limit reached: run again with the saved results to continue", flush=True)
            return
        if a.stage == "test":
            sec = r["history"][0]["sec"]
            print(f"  {cfg['model']}: {sec:.1f}s per epoch, about {sec * step / 60:.1f} min on all data", flush=True)
        else:
            print(f"DONE {tag}: val macro-F1 {r['val']['macro_f1']:.4f}", flush=True)


def report_tuning(a, out):
    """Pick the best setup of each model on validation, once all its runs are done."""
    best_path = out / "best.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else {}
    for m in a.models:
        paths = [out / "tune" / f"{train.tag_of(c)}.json" for _, c in jobs(a, out) if c["model"] == m]
        if not all(p.exists() for p in paths):
            print(f"{m}: tuning not finished", flush=True)
            continue
        rows = []
        for p in paths:
            r = json.loads(p.read_text())
            rows.append({"optimizer": r["optimizer"], "scheduler": r["scheduler"],
                         "val_macro_f1": r["val"]["macro_f1"], "best_epoch": r["best_epoch"],
                         "epochs_run": r["epochs_run"], "test_macro_f1": r["test"]["macro_f1"]})
        df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False, ignore_index=True)
        # test scores are shown only for the winner and the AdamW default, so
        # the choice never looks at the test set
        show = (df.index == 0) | ((df.optimizer == "adamw") & (df.scheduler == "none"))
        df.loc[~show, "test_macro_f1"] = None
        df.to_csv(out / f"tuning_{m}.csv", index=False)
        print(f"\n{m}\n{df.round(4).to_string(index=False, na_rep='-')}\n", flush=True)
        best[m] = {"optimizer": df.optimizer[0], "scheduler": df.scheduler[0]}
    best_path.write_text(json.dumps(best, indent=2))


def summarize(out):
    rows = []
    for p in sorted((out / "full").glob("*.json")):
        r = json.loads(p.read_text())
        rows.append({k: r[k] for k in ("model", "arm", "split", "seed", "optimizer", "scheduler",
                                       "epochs_run", "best_epoch", "train_minutes")}
                    | {"val_macro_f1": r["val"]["macro_f1"], "test_macro_f1": r["test"]["macro_f1"],
                       "unseen_macro_f1": r["test_unseen"]["macro_f1"],
                       "benign_fpr": r["test"]["benign_fpr"]})
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)


def main(argv=None):
    words = lambda s: s.split(",")  # noqa: E731
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["test", "tune", "full"])
    ap.add_argument("--flows", required=True, help="flows.parquet from prepare_csv.py")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", type=words, default=list(train.MODELS))
    ap.add_argument("--optimizers", type=words, default=list(OPTIMIZERS))
    ap.add_argument("--arms", type=words, help="full stage: replaces the 42-run plan")
    ap.add_argument("--splits", type=words, help="full stage: replaces the 42-run plan")
    ap.add_argument("--seeds", type=lambda s: [int(v) for v in s.split(",")], help="full stage: same")
    ap.add_argument("--epochs", type=int, help="maximum epochs (default depends on the model)")
    ap.add_argument("--best", help="best.json from the tune stage")
    ap.add_argument("--hours", type=float, default=11.0, help="stop cleanly before this many hours")
    ap.add_argument("--step", type=int, default=1, help="full stage: keep every step-th slice (1 = all data)")
    ap.add_argument("--test-step", type=int, default=20, help="test stage: keep every n-th slice")
    ap.add_argument("--tune-step", type=int, default=10, help="tune stage: keep every n-th slice")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    argv = sys.argv[1:] if argv is None else argv
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + a.hours * 3600
    if a.worker:
        work(a, out, deadline)
        return
    for lock in (out / "locks").glob("*"):               # left over from an earlier session
        lock.unlink()
    n = torch.cuda.device_count()
    print(f"device: {train.DEVICE}, GPUs: {n}", flush=True)
    failed = False
    if n > 1:
        threads = str(max(1, (os.cpu_count() or 2) // n))
        workers = [subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *argv, "--worker"],
                                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), OMP_NUM_THREADS=threads))
                   for i in range(n)]
        failed = any([w.wait() for w in workers])
    else:
        work(a, out, deadline)
    if a.stage == "tune":
        report_tuning(a, out)
    elif a.stage == "full":
        summarize(out)
    if failed:
        sys.exit("a worker stopped with an error, see the messages above")


if __name__ == "__main__":
    main()
