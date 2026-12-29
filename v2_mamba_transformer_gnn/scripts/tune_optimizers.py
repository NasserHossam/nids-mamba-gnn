"""Compare optimizers and schedules for one model and pick one on validation.

  python -m scripts.tune_optimizers --model mlp_deep
  python -m scripts.tune_optimizers --model mlp_deep --seeds 11,12,13 --split time

Every setup is trained with scripts.run_supervised (finished runs are reused) and
ranked by its mean validation macro-F1. Test scores are shown only for the winner
and the baseline (AdamW, constant lr), so the choice never looks at the test set.
Extra options go to every run after "--", e.g.  -- --ema 0.999 --dropout 0.3
Writes results/<split dir>/tuning_<model>_<arm><extra options>.csv.
"""
import argparse, itertools, json, subprocess, sys
import numpy as np, pandas as pd
from src.optim import OPTIMIZERS, SCHEDULERS
from src.supervised import SPLITS, out_dir


def run_name(cmd_args):
    """The output name run_supervised will use for these arguments."""
    from scripts.run_supervised import parser, run_tag
    return run_tag(parser().parse_args(cmd_args))


def names(choices):
    def parse(s):
        v = s.split(",")
        bad = [x for x in v if x not in choices]
        if bad:
            raise argparse.ArgumentTypeError(f"unknown {bad}, choose from {choices}")
        return v
    return parse


def main():
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    extra = argv[cut + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlp_deep")
    ap.add_argument("--arm", default="none")
    ap.add_argument("--split", default="random", choices=SPLITS)
    ap.add_argument("--seeds", default="11")
    ap.add_argument("--optimizers", type=names(OPTIMIZERS), default=list(OPTIMIZERS))
    ap.add_argument("--schedulers", type=names(SCHEDULERS), default=["none", "cosine"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv[:cut])
    base = ("adamw", "none")
    setups = [base] + [s for s in itertools.product(a.optimizers, a.schedulers) if s != base]
    out, rows = out_dir(a.split), []
    for opt, sch in setups:
        val, test, fpr = [], [], []
        for seed in a.seeds.split(","):
            args = ["--model", a.model, "--arm", a.arm, "--split", a.split, "--seed", seed,
                    "--optimizer", opt, "--scheduler", sch] + extra + (["--quick"] if a.quick else [])
            path = out / f"{run_name(args)}.json"
            if not path.exists():
                print("training", path.stem, flush=True)
                subprocess.run([sys.executable, "-m", "scripts.run_supervised"] + args,
                               check=True, stdout=subprocess.DEVNULL)
            r = json.loads(path.read_text())
            val.append(r["val"]["macro_f1"]); test.append(r["test"]["macro_f1"])
            fpr.append(r["test"]["benign_fpr"])
        rows.append({"optimizer": opt, "scheduler": sch, "seeds": len(val),
                     "val_macro_f1": np.mean(val), "val_std": np.std(val, ddof=1) if len(val) > 1 else np.nan,
                     "test_macro_f1": np.mean(test), "test_benign_fpr": np.mean(fpr)})
    df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False, ignore_index=True)
    is_base = (df.optimizer == base[0]) & (df.scheduler == base[1])
    df.loc[~(is_base | (df.index == 0)), ["test_macro_f1", "test_benign_fpr"]] = np.nan
    # base setup plus any extra options, without the seed
    label = run_name(["--model", a.model, "--arm", a.arm] + extra).rsplit("_s", 1)[0] + ("_quick" if a.quick else "")
    df.to_csv(out / f"tuning_{label}.csv", index=False)
    print(df.round(4).to_string(index=False, na_rep="-"))
    print(f"\nbest on validation: --optimizer {df.optimizer[0]} --scheduler {df.scheduler[0]}")


if __name__ == "__main__":
    main()
