# NIDS: Mamba, Transformer and GNN Intrusion Detection on a CPU

Supervised network intrusion detection on NetFlow data (NF-ToN-IoT-v2), comparing Time-Series Mamba, Vision Mamba, a Transformer, a graph neural network and a TCN, with GAN-generated flows to balance rare attack classes. Everything runs on a laptop CPU: Mamba is implemented in plain PyTorch, with no CUDA kernels.

The repository holds both versions of the project, each in its own self-contained folder:

| Folder | Version | Models |
|---|---|---|
| [`v1_autoencoder_tcn/`](v1_autoencoder_tcn) | 1: unsupervised, trained on benign traffic only | Isolation Forest, One-Class SVM, dense autoencoder, TCN masked autoencoder, EVT thresholds |
| [`v2_mamba_transformer_gnn/`](v2_mamba_transformer_gnn) | 2: supervised, names the attack type | Time-Series Mamba, Vision Mamba, Transformer, GNN, TCN and MLP classifiers, GAN balancing |

The sections below describe version 2. See [Version 1](#version-1-unsupervised-tcn--evt) at the end.

- All code, results and charts in one notebook, no training or dataset needed: [NIDS_Full_Notebook.ipynb](NIDS_Full_Notebook.ipynb)
- Results report (PDF): [v2_mamba_transformer_gnn/reports/NIDS_Results_Report.pdf](v2_mamba_transformer_gnn/reports/NIDS_Results_Report.pdf)
- Version 1 report: [v1_autoencoder_tcn/report/NIDS-TCN-EVT-Report.docx](v1_autoencoder_tcn/report/NIDS-TCN-EVT-Report.docx)

## Main findings

- **Context beats single flows.** Models that see a window of the same host's flows (Transformer, TCN, Mamba) or the IP graph (GNN) reach 0.80 to 0.84 test macro-F1 on average, against 0.77 for a per-flow MLP. The gain is largest on xss and injection.
- **Time-Series Mamba and the Transformer are tied at the top:** Mamba + GAN 0.839 ± 0.023 and Transformer 0.832 ± 0.014 macro-F1 over 3 seeds; the gap is smaller than the seed spread. The Transformer has the fewest benign false alarms (2.1%) and trains in 4 minutes; Mamba trains 3 to 9 times slower on a CPU. Mamba + GAN also has the best single run (0.858).
- **Vision Mamba is close behind** (0.826 ± 0.025 with GAN) but is the slowest model to train.
- **GAN balancing gives no gain larger than the seed-to-seed spread** for any of the six models (at most +0.009 on the mean). On the GNN it lowers rare-class recall (0.71 to 0.63) and nearly doubles benign false alarms. Class weights and SMOTE do worse than no balancing on the MLP.
- **The GAN's flows are useful but unrealistic:** a classifier trained only on them reaches 0.75 macro-F1 on real flows, but a detector separates them from real flows perfectly (AUROC 1.0). None are copies. SMOTE's flows look real because 59% are exact copies.
- **mitm is never detected:** the test slices hold only 15 mitm flows.

## Results

Test macro-F1 on the same 55,000 test flows. Mean ± std over seeds 11, 12 and 13 where three runs exist. Train time is from seed 11; the later Mamba seeds shared the CPU with other jobs, so their times are not comparable.

| Model | Balancing | Runs | Macro-F1 | Rare-class recall | Benign false alarms | Train time (min) |
|---|---|---|---|---|---|---|
| Time-Series Mamba | GAN | 3 | 0.839 ± 0.023 | 0.705 | 3.2% | 35 |
| Transformer | none | 3 | 0.832 ± 0.014 | 0.711 | 2.1% | 4 |
| Time-Series Mamba | none | 3 | 0.832 ± 0.013 | 0.721 | 3.0% | 13 |
| Transformer | GAN | 3 | 0.831 ± 0.028 | 0.707 | 2.8% | 7 |
| Vision Mamba | GAN | 3 | 0.826 ± 0.025 | 0.712 | 2.5% | 117 |
| Vision Mamba | none | 3 | 0.817 ± 0.026 | 0.710 | 2.8% | 51 |
| GNN (E-GraphSAGE) | none | 3 | 0.811 ± 0.044 | 0.712 | 5.9% | 4 |
| TCN | GAN | 3 | 0.811 ± 0.021 | 0.709 | 3.6% | 2 |
| GNN (E-GraphSAGE) | GAN | 3 | 0.806 ± 0.019 | 0.629 | 10.9% | 5 |
| TCN | none | 3 | 0.803 ± 0.003 | 0.711 | 3.2% | 2 |
| MLP | none | 3 | 0.771 ± 0.012 | 0.693 | 4.6% | 2 |
| MLP | GAN | 3 | 0.771 ± 0.019 | 0.699 | 4.3% | 2 |
| MLP | SMOTE | 1 | 0.733 | 0.703 | 7.2% | 2 |
| MLP | class weights | 1 | 0.727 | 0.703 | 10.0% | 2 |

Rare-class recall is the mean recall over injection, mitm, backdoor and ransomware, the four classes topped up with synthetic flows. Averaging the class probabilities of four models (Mamba + GAN, Transformer, Vision Mamba + GAN, GNN + GAN) gives 0.865; its members were chosen on test scores, so treat it as exploratory.

Full tables: `results/supervised/summary.csv` (every run) and `results/supervised/summary_seeds.csv` (mean ± std).

### Later traffic (time-ordered split)

Re-splitting the same 78 slices by time (within each attack group: earliest 70% train, next 15% validation, latest 15% test) halves every model's macro-F1: 0.36 to 0.42, against 0.75 to 0.84 on the random split (seed 11, one run each). Models still flag 79% to 92% of later attacks as attacks but often name the wrong type: most later dos and mitm flows are labelled benign. The context models no longer beat the MLP. Results are in `results/supervised_time/`; rerun with `python -m scripts.build_pool --split time` then `sh scripts/run_time_split.sh`.

## How it works

**Labelled pool.** The original train and validation splits are benign only, so labelled attacks come from the later rows. `scripts/build_pool.py` cuts that range into slices of 5,000 consecutive flows and assigns whole slices to train (56), validation (11) and test (11), so that every attack class appears in each split. All models use exactly these flows. Features are the 28 NetFlow v2 columns, `log1p`-scaled and clipped at ±5 standard deviations, with the scaler fitted on train slices only.

**Four views of the same flows.**

| View | Model | Input |
|---|---|---|
| Flow | MLP | one flow |
| Sequence | Time-Series Mamba, Transformer, TCN | per-host window of 16 flows |
| Image | Vision Mamba | the window as a 16 × 28 grid, cut into 1 × 14 patches, scanned by rows then columns |
| Graph | E-GraphSAGE | one graph per slice: IP endpoints are nodes, flows are edges |

**Class balancing.** `scripts/make_synth.py` trains a conditional WGAN-GP (`src/gan.py`) on attack flows and tops each rare class up to 20,000 training flows. SMOTE is the comparison. Synthetic flows enter training only. Window models get copies of real windows with the class's flows swapped for synthetic ones. The GNN gets synthetic edges between the endpoints of real edges of the same class.

**Mamba on a CPU.** `src/mamba.py` implements the selective state-space scan in plain PyTorch, both as a sequential loop and as a parallel (Hillis-Steele) scan, with bidirectional layers and a streaming `step()`. `tests/test_mamba.py` checks the scan against a naive recurrence, causality and streaming. Per training epoch over 500,000 flows, Mamba takes 12 to 102 minutes depending on window length, against 1 to 3 minutes for the Transformer (`scripts/bench_cpu.py`, `results/cpu_benchmark*.csv`).

## Repository layout

```
data/                       NOT committed, shared: raw CSVs, processed splits, the labelled pools
v1_autoencoder_tcn/         version 1 (unsupervised)
    notebooks/              experiments and data preparation (numbered in run order)
    src/                    features, TCN, windows, thresholds, EVT, alerts
    results/                result tables, trained weights
    report/                 report and figures
    tests/
v2_mamba_transformer_gnn/   version 2 (supervised)
    src/                    models, GAN, training loop
    scripts/                command-line experiments
    results/                supervised/ (random split), supervised_time/ (later traffic), CPU benchmark
    reports/                results report, slides, proposal
    tests/
```

Each folder has its own `src` package; `features.py`, `tcn.py` and the path settings in `pipeline.py` exist in both so that neither version depends on the other. Paths named below are relative to `v2_mamba_transformer_gnn/` unless they say otherwise.

Version 2 code:

| File | Purpose |
|---|---|
| `src/supervised.py` | Classes, window and graph builders, metrics, training loop |
| `src/models_sup.py` | MLP, sequence classifier (Mamba / Transformer), TCN, Vision Mamba, E-GraphSAGE |
| `src/mamba.py` | Pure-PyTorch Mamba: selective scan, mixer, layers |
| `src/transformer.py` | Transformer encoder used by the sequence classifier |
| `src/gan.py` | Conditional WGAN-GP for tabular flows, and SMOTE |
| `scripts/build_pool.py` | Builds the labelled pool and its splits |
| `scripts/make_synth.py` | Trains the GAN, makes GAN and SMOTE flows, runs the quality checks |
| `scripts/run_supervised.py` | Trains and tests one model with one balancing method |
| `scripts/summarize_supervised.py` | Collects every run into summary tables; optional fusion |
| `scripts/bench_cpu.py` | CPU speed and memory benchmark, Transformer vs Mamba |
| `scripts/run_*.sh` | The full experiment queues |

## Setup

Python 3.12.

```bash
python -m venv nids-env
source nids-env/bin/activate          # Windows: nids-env\Scripts\activate
pip install -r requirements.txt
(cd v1_autoencoder_tcn && python -m pytest tests -q)
(cd v2_mamba_transformer_gnn && python -m pytest tests -q)
```

### Data

1. Download **NF-ToN-IoT-v2** (CSV) from the University of Queensland dataset page: https://www.cyber.uq.edu.au/project/machine-learning-based-nids-datasets
2. Unzip it under `data/` (git-ignored).
3. Set the CSV path at the top of `v1_autoencoder_tcn/notebooks/02_make_splits.ipynb` and run it. It writes the time-ordered splits to `data/processed/`.

Academic use of the dataset requires citing the papers listed on that page.

## Running version 2

From the version 2 folder:

```bash
cd v2_mamba_transformer_gnn
python -m scripts.build_pool                     # labelled pool and splits
python -m scripts.make_synth                     # GAN + SMOTE flows and quality checks (~25 min)
python -m scripts.run_supervised --model transformer --arm gan --seed 11
sh scripts/run_all_required.sh                   # every required run (several hours on a CPU)
sh scripts/run_seeds.sh                          # seeds 12-13 for MLP, GNN, TCN, Transformer
sh scripts/run_seeds_mamba.sh                    # seeds 12-13 for the Mamba models (~7 hours)
python -m scripts.build_pool --split time        # time-ordered split (later-traffic test)
sh scripts/run_time_split.sh                     # GAN refit + MLP, TCN, Transformer, GNN on it (~1 hour)
python -m scripts.summarize_supervised --fuse mamba_gan,transformer_none,vmamba_gan,gnn_gan
```

Models: `mlp`, `tcn`, `transformer`, `mamba`, `vmamba`, `gnn`. Balancing: `none`, `weights`, `smote`, `gan`. Add `--quick` for a small smoke run. Each run writes `results/supervised/<model>_<arm>_s<seed>.json`; test-set probabilities (`preds/`), synthetic flows and logs are git-ignored.

### Deeper MLP and optimizer options

`mlp_deep` has 4 hidden layers (256, 256, 128, 64) with LayerNorm, GELU and dropout; `mlp` stays the 2-layer baseline. These options work with every model:

| Option | Values |
|---|---|
| `--optimizer` | `adamw` (default), `adam`, `nadam`, `radam`, `rmsprop`, `sgd`, `lion` |
| `--scheduler` | `none` (default), `cosine` (with warmup), `onecycle` |
| `--lr`, `--weight-decay` | the default learning rate depends on the optimizer |
| `--ema`, `--label-smoothing` | off by default; try 0.999 and 0.05 |
| `--hidden`, `--dropout` | `mlp_deep` only |

```bash
python -m scripts.run_supervised --model mlp_deep --optimizer lion --scheduler cosine
python -m scripts.tune_optimizers --model mlp_deep --seeds 11,12,13   # compare all, pick on validation
sh scripts/run_optim.sh                                               # the same on both splits
```

The defaults reproduce the setup of the results above. Non-default options are added to the output file name. No results for these options are reported yet.

## Limitations

- One dataset. On later traffic (time-ordered split) macro-F1 drops to about 0.4, so the headline numbers hold only for traffic like the training period.
- The dataset has no timestamps, so row order stands in for time when building windows.
- Window models train for 4 epochs because of CPU cost, which may understate Mamba more than the cheaper models.
- Only 15 mitm flows in the test slices, so mitm cannot be evaluated.
- Three seeds per model is enough to show that the top models overlap, not to rank them.

## Version 1: unsupervised TCN + EVT

The first version trained detectors on **benign traffic only** (Isolation Forest, One-Class SVM, dense autoencoder, TCN masked autoencoder) and set alert thresholds with percentile, mean + k·std, MAD and extreme-value (EVT) methods. The code, notebooks and results are in [`v1_autoencoder_tcn/`](v1_autoencoder_tcn); the exact state of that submission is the tag [`v1-tcn-evt`](../../tree/v1-tcn-evt), and the write-up is the [version 1 report](v1_autoencoder_tcn/report/NIDS-TCN-EVT-Report.docx).

Version 1 findings:

- Near in time, the flow-level autoencoder ranks attacks well (tune AUROC 0.953 ± 0.016 over five seeds).
- Far in time, every model is close to or below chance (test AUROC 0.39 to 0.52), because the benign traffic itself changes.
- The TCN masked autoencoder misses scanning, since repeated flows are easy to rebuild from their neighbours.
- EVT matches a plain percentile threshold.
- No transfer from ToN-IoT to UNSW-NB15 (AUROC 0.24 to 0.39).

Version 1 notebooks, in run order:

| Notebook | What it does |
|---|---|
| `01_explore` | Class counts, columns, hosts |
| `02_make_splits` | Time-ordered train / val / tune / test splits (also needed by version 2) |
| `03_m1_isolation_forest` | Isolation Forest baseline |
| `04_m3_autoencoder`, `05_m3_autoencoder_v2` | Dense autoencoder, feature sets v1 and v2 |
| `07_m2_ocsvm` | One-Class SVM |
| `06_compare_baselines` | Flow-level comparison |
| `08_thresholds`, `09_evt` | Threshold methods and EVT |
| `10_make_windows`, `11_m4_tcn` | Per-host windows and the TCN masked autoencoder |
| `12_window_level_comparison`, `13_scanning_check`, `14_evt_windows` | Window-level results |
| `15_multiseed` | Five seeds |
| `16_prepare_unsw`, `17_cross_dataset`, `18_unsw_control` | Cross-dataset test |
| `19_alert_demo` | JSON alert prototype (`v1_autoencoder_tcn/src/alerts.py`) |
| `20_figures` | Report figures |
