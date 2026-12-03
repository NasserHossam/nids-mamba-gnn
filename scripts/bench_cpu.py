"""CPU cost of Time-Series Mamba vs Transformer against sequence length.

Each (model, L) runs in its own subprocess so peak memory is measured per config.
Usage (from the repo root):
    python -m scripts.bench_cpu                 # full sweep, writes results/cpu_benchmark.csv
    python -m scripts.bench_cpu --one mamba 64  # a single config, prints one JSON line
"""
import argparse, json, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
F_DIM, D, LAYERS = 28, 64, 2
TRAIN_BS, INFER_BS = 64, 256
TRAIN_FLOWS = 500_000            # training subset size in the proposal's compute budget


def run_one(model_name, L, steps):
    import psutil, torch
    from src.mamba import MambaMAE
    from src.tcn import masked_loss, random_mask
    from src.transformer import TransformerMAE

    torch.manual_seed(0)
    if model_name.startswith("mamba"):
        scan = "parallel" if model_name == "mamba-par" else "sequential"
        model = MambaMAE(F_DIM, d=D, n_layers=LAYERS, scan=scan)
    else:
        model = TransformerMAE(F_DIM, d=D, n_layers=LAYERS, max_len=max(L, 16))
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    x = torch.randn(TRAIN_BS, L, F_DIM)
    valid = torch.ones(TRAIN_BS, L, dtype=torch.bool)

    def train_step():
        opt.zero_grad()
        masked_loss(model, x, valid, random_mask(valid)).backward()
        opt.step()

    model.train()
    train_step()                                     # warm-up
    t = []
    for _ in range(steps):
        t0 = time.perf_counter(); train_step(); t.append(time.perf_counter() - t0)
    step_s = statistics.median(t)

    model.eval()
    xi = torch.randn(INFER_BS, L, F_DIM)
    vi = torch.ones(INFER_BS, L, dtype=torch.bool)
    mi = torch.zeros(INFER_BS, L, dtype=torch.bool)
    with torch.no_grad():
        model(xi, vi, mi)
        t = []
        for _ in range(steps):
            t0 = time.perf_counter(); model(xi, vi, mi); t.append(time.perf_counter() - t0)
    infer_s = statistics.median(t)

    windows_per_epoch = TRAIN_FLOWS / L
    return {
        "model": model_name, "L": L,
        "params": sum(p.numel() for p in model.parameters()),
        "train_step_s": round(step_s, 4),
        "epoch_min_500k_flows": round(windows_per_epoch / TRAIN_BS * step_s / 60, 1),
        "infer_flows_per_s": round(INFER_BS * L / infer_s),
        "peak_ram_mb": round(psutil.Process().memory_info().peak_wset / 2**20),
        "threads": torch.get_num_threads(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", nargs=2, metavar=("MODEL", "L"))
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--lengths", default="16,32,64,128,256,512")
    ap.add_argument("--models", default="transformer,mamba")
    ap.add_argument("--out", default=str(ROOT / "results" / "cpu_benchmark.csv"))
    a = ap.parse_args()

    if a.one:
        print(json.dumps(run_one(a.one[0], int(a.one[1]), a.steps)))
        return

    import pandas as pd
    rows = []
    for L in map(int, a.lengths.split(",")):
        for m in a.models.split(","):
            r = subprocess.run([sys.executable, "-m", "scripts.bench_cpu", "--one", m, str(L),
                                "--steps", str(a.steps)], cwd=ROOT, capture_output=True, text=True)
            if r.returncode:
                print(f"{m} L={L} failed:\n{r.stderr[-2000:]}")
                continue
            rows.append(json.loads(r.stdout.strip().splitlines()[-1]))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
