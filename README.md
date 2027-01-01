# Does context help? Deep models for network intrusion detection on 16.9 million flows

Seven deep models that read the same NetFlow records as **single flows**, **windows of flows** or **graphs**, trained on all 16,940,496 flows of NF-ToN-IoT-v2 (10 classes) and compared under the same split, features and metrics.

| Model | Input | Parameters | Best optimizer |
|---|---|---:|---|
| MLP (baseline) | one flow | 21,514 | RAdam, cosine |
| Deeper MLP | one flow | 116,426 | RAdam, cosine |
| E-GraphSAGE | graph of 5,000 flows (hosts are nodes) | 34,506 | Lion |
| TCN | 16 flows of a host | 76,746 | RAdam, cosine |
| Transformer | 16 flows of a host | 106,826 | AdamW, cosine |
| Mamba | 16 flows of a host | 133,386 | Lion |
| Vision Mamba | 16 x 28 image | 133,578 | AdamW |

![Pipeline](figures/fig_pipeline.png)

## Results

No balancing, mean of three seeds on the random split. Later traffic is a single run.

| Model | Macro-F1, all test flows | Unseen flows | Unseen, 7 large classes | False alarms | Later traffic |
|---|---:|---:|---:|---:|---:|
| MLP | 0.900 | 0.691 | 0.791 | 1.6% | 0.58 |
| Deeper MLP | 0.894 | 0.679 | 0.793 | 1.7% | 0.60 (SGD) |
| E-GraphSAGE | 0.827 | 0.662 | 0.831 | 0.9% | 0.42 |
| TCN | 0.892 | 0.718 | 0.841 | 0.5% | 0.63 |
| Transformer | 0.888 | 0.720 | 0.845 | 0.5% | 0.62 |
| Mamba | 0.880 | 0.717 | 0.844 | 0.5% | 0.56 |
| Vision Mamba | 0.902 | 0.756 | 0.845 | 0.6% | 0.57 |

- **On a random split the small MLP matches the best model.** 83% of test flows have exactly the same feature values as some training flow.
- **On flows not seen in training, window models are better** and raise about a third as many false alarms. Without mitm, backdoor and ransomware (very few unseen flows) they still lead the MLP by about 0.05, and Vision Mamba, Mamba and the Transformer are level.
- **Every model degrades on later traffic** (macro-F1 0.42 to 0.63).
- **No balancing method helps every model.** Class weights helped the Transformer and Mamba and hurt the MLP.

![Summary](figures/fig_summary.png)

Limits: one dataset from one testbed; flows of one attack can fall on both sides of the random split; the window models also read later flows of their window, so they are not live detectors; the GAN and later-traffic results are single runs.

## Layout

| Folder | Contents |
|---|---|
| `src/` | models, Mamba in plain PyTorch, optimizers, GAN balancing, metrics |
| `experiments/` | data preparation, full-data loader, training, the tuning and full stages |
| `results/` | every full-data run (`runs/`), optimizer tuning (`tuning/`), summary tables |
| `analysis/` | scripts that draw every chart from `results/` |
| `figures/` | the charts |
| `tests/` | tests of the Mamba scan and the optimizers |

## Running

Get NF-ToN-IoT-v2 (NetFlow V2 datasets, University of Queensland). The data is not included.

```
pip install -r requirements.txt
python -m pytest tests
python experiments/prepare_csv.py NF-ToN-IoT-v2.csv data/flows.parquet
python experiments/run.py tune --flows data/flows.parquet --out results
python experiments/run.py full --flows data/flows.parquet --out results
```

Training the full data needs a GPU; the reported runs used Kaggle T4 GPUs (about 57 GPU-hours). `python experiments/make_notebook.py full` packs the code into a Kaggle notebook (set `KAGGLE_USERNAME` first).

To redraw the charts from the saved results:

```
python analysis/figures.py
python analysis/figures2.py
```
