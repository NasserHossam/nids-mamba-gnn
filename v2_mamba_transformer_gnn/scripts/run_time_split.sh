#!/bin/sh
# Time-ordered split: within each class group, the earliest 70% of slices train,
# the next 15% validate and the latest 15% test. Needs data/processed/pool_time.parquet
# (python -m scripts.build_pool --split time). Results go to results/supervised_time/.
set -e
mkdir -p results/supervised_time/logs
python -m scripts.make_synth --split time > results/supervised_time/logs/make_synth.log 2>&1
for m in mlp tcn transformer gnn; do for arm in none gan; do
  python -m scripts.run_supervised --split time --model $m --arm $arm --seed 11 \
    > results/supervised_time/logs/${m}_${arm}_s11.log 2>&1
done; done
python -m scripts.summarize_supervised --split time > results/supervised_time/logs/summary.log 2>&1
echo done > results/supervised_time/logs/done.txt
