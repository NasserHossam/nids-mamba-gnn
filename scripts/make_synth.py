"""Fit the conditional tabular GAN and SMOTE on the training slices, top each
attack class up to TARGET flows, and check the synthetic data.

Writes results/supervised/synth_gan.npz, synth_smote.npz and synth_quality.json.
Usage: python -m scripts.make_synth [--steps 3000] [--target 20000]
"""
import argparse, time
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from src.gan import CondTabularGAN, needed, smote
from src.pipeline import DATA, RESULTS
from src.supervised import CLASSES, FEATURES, N_CLASSES, SPLITS, out_dir, pool_path, save_json

OUT = RESULTS / "supervised"


def cap_per_class(x, y, cap, rng):
    keep = np.concatenate([rng.permutation(np.flatnonzero(y == k))[:cap] for k in np.unique(y)])
    return x[keep], y[keep]


def quality(name, xs, ys, xtr, ytr, xva, yva, rng):
    attack = list(np.unique(ys))
    q = {"method": name}
    # 1. fidelity: mean per-column KS statistic, per class
    q["ks_mean"] = {CLASSES[k]: float(np.mean([ks_2samp(xs[ys == k][:, j], xtr[ytr == k][:, j]).statistic
                                               for j in range(xs.shape[1])])) for k in attack}
    # 2. detectability: can a classifier tell synthetic from real? (0.5 = cannot)
    xr, _ = cap_per_class(xtr[np.isin(ytr, attack)], ytr[np.isin(ytr, attack)], 2000, rng)
    xf, _ = cap_per_class(xs, ys, 2000, rng)
    X = np.r_[xr, xf]; Y = np.r_[np.zeros(len(xr)), np.ones(len(xf))]
    p = rng.permutation(len(X)); X, Y = X[p], Y[p]; h = len(X) // 2
    clf = HistGradientBoostingClassifier(max_iter=200).fit(X[:h], Y[:h])
    q["detectability_auroc"] = float(roc_auc_score(Y[h:], clf.predict_proba(X[h:])[:, 1]))
    # 3. usefulness: train on synthetic, test on real (TSTR) vs train on real (TRTR)
    mva = np.isin(yva, attack)
    xs_c, ys_c = cap_per_class(xs, ys, 2000, rng)
    xt_c, yt_c = cap_per_class(xtr[np.isin(ytr, attack)], ytr[np.isin(ytr, attack)], 2000, rng)
    for tag, (a, b) in {"tstr": (xs_c, ys_c), "trtr": (xt_c, yt_c)}.items():
        m = HistGradientBoostingClassifier(max_iter=200).fit(a, b)
        q[f"{tag}_macro_f1_val"] = float(f1_score(yva[mva], m.predict(xva[mva]), average="macro"))
    # 4. memorisation: synthetic-to-real nearest distance vs real-val-to-real-train distance
    nn_ = NearestNeighbors(n_neighbors=1).fit(xt_c)
    d_syn = nn_.kneighbors(xs_c)[0].ravel()
    d_val = nn_.kneighbors(xva[mva][:4000])[0].ravel()
    q["nn_dist_median_synth"] = float(np.median(d_syn))
    q["nn_dist_median_real_val"] = float(np.median(d_val))
    q["share_synth_exact_copies"] = float((d_syn < 1e-6).mean())
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--target", type=int, default=20000)
    ap.add_argument("--split", default="random", choices=SPLITS)
    a = ap.parse_args()
    OUT = out_dir(a.split); OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)

    pool = pd.read_parquet(pool_path(a.split))
    tr, va = pool[pool.split == "train"], pool[pool.split == "val"]
    xtr, ytr = tr[FEATURES].to_numpy(np.float32), tr["y"].to_numpy()
    xva, yva = va[FEATURES].to_numpy(np.float32), va["y"].to_numpy()
    attack = list(range(1, N_CLASSES))
    need = needed(ytr, attack, a.target)
    print("synthetic flows needed per class:", {CLASSES[k]: v for k, v in need.items() if v})

    t0 = time.time()
    gan = CondTabularGAN(N_CLASSES, steps=a.steps).fit(xtr[ytr > 0], ytr[ytr > 0], attack)
    gan_sec = time.time() - t0
    parts = {"gan": {}, "smote": {}}
    for k, n in need.items():
        if n:
            parts["gan"][k] = gan.sample(k, n)
            parts["smote"][k] = smote(xtr[ytr == k], n, seed=11 + k)

    report = {"target_per_class": a.target, "needed": {CLASSES[k]: v for k, v in need.items()},
              "gan_fit_seconds": round(gan_sec), "gan_steps": a.steps}
    for name, d in parts.items():
        xs = np.concatenate(list(d.values())); ys = np.concatenate([np.full(len(v), k) for k, v in d.items()])
        np.savez_compressed(OUT / f"synth_{name}.npz", x=xs, y=ys)
        report[name] = quality(name, xs, ys, xtr, ytr, xva, yva, rng)
        print(name, {k: v for k, v in report[name].items() if k != "ks_mean"})
    save_json(OUT / "synth_quality.json", report)


if __name__ == "__main__":
    main()
