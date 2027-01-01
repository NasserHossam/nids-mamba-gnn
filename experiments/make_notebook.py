"""Pack the code into one Kaggle notebook.

  python make_notebook.py            # stage "test"
  python make_notebook.py tune       # or full
  python make_notebook.py full --models mamba,vmamba
Writes kaggle/nids_v3.ipynb and kaggle/kernel-metadata.json. Run it again after
changing any source file.

To continue the unfinished runs of an earlier session in a new notebook, set
NB_NAME (the new notebook) and NB_SOURCES (the notebooks to continue, commas):
their saved results are attached as inputs (Kaggle "kernel_sources").
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
USER = os.environ.get("KAGGLE_USERNAME", "your-username")
SRC = ["__init__", "features", "optim", "mamba", "tcn", "transformer", "models_sup", "supervised", "gan"]


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "test"
    extra = " ".join(sys.argv[2:])
    cells = [cell("markdown", "# Network intrusion detection on the full data\n\nMade by `make_notebook.py`. "
                              "Change `STAGE` in the last cells: `test`, then `tune`, then `full`."),
             cell("code", "import os\nos.makedirs('src', exist_ok=True)")]
    files = [(f"src/{n}.py", ROOT / "src" / f"{n}.py") for n in SRC]
    files += [(n, HERE / n) for n in ("data.py", "train.py", "run.py")]
    for name, path in files:
        text = path.read_text(encoding="utf-8")
        cells.append(cell("code", f"%%writefile {name}\n{text or chr(10)}"))
    best = HERE / os.environ.get("NB_BEST", "best.json")  # the optimizer of each model
    if best.exists():
        cells.append(cell("code", "os.makedirs('results', exist_ok=True)"))
        cells.append(cell("code", f"%%writefile results/best.json\n{best.read_text(encoding='utf-8')}"))
    sources = [n for n in os.environ.get("NB_SOURCES", "").split(",") if n]
    cells.append(cell("code", f'''STAGE = "{stage}"      # "test", "tune" or "full"
EXTRA = "{extra}"          # e.g. "--models mamba,vmamba --splits random"
RESUME = {bool(sources)}        # True: this session continues an earlier one
'''))
    cells.append(cell("code", '''import glob, os, shutil, subprocess
def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert hits, f"{name} not found: add the dataset to the notebook (Add Input)"
    return hits[0]
flows = find("flows.parquet")

# continue from an earlier session: add that notebook's output as an input
for old in glob.glob("/kaggle/input/**/results", recursive=True):
    shutil.copytree(old, "results", dirs_exist_ok=True)
    print("restored", old)
finished = glob.glob("results/full/*.json")
partial = glob.glob("results/full/ckpt/*[!t].pt")      # not the *_best.pt files
print(f"{len(finished)} runs already finished, {len(partial)} stopped part way")
# without this, a missing input would silently train everything again
assert finished or partial or not RESUME, "no saved results found in the inputs"
!nvidia-smi --query-gpu=name,memory.total --format=csv
'''))
    cells.append(cell("code", '!python run.py {STAGE} --flows "{flows}" --out results {EXTRA}'))
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}}}
    name = os.environ.get("NB_NAME", "nids-full-data")      # a second name = a second session
    out = HERE / ("kaggle" if name == "nids-full-data" else f"kaggle_{name}")
    out.mkdir(exist_ok=True)
    (out / "nids_v3.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {"id": f"{USER}/{name}", "title": name, "code_file": "nids_v3.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "machine_shape": "NvidiaTeslaT4", "enable_internet": False,
            "dataset_sources": [f"{USER}/nids-ton-iot-v2-flows"],
            "competition_sources": [], "kernel_sources": [f"{USER}/{n}" for n in sources]}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", out / "nids_v3.ipynb", "stage =", stage)


if __name__ == "__main__":
    main()
