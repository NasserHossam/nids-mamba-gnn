#!/bin/sh
# Extra seeds for the cheaper models (Mamba / Vision Mamba too slow on CPU).
for s in 12 13; do for m in mlp gnn tcn transformer; do for arm in none gan; do
  python -m scripts.run_supervised --model $m --arm $arm --seed $s > results/supervised/logs/${m}_${arm}_s$s.log 2>&1
done; done; done
echo done > results/supervised/logs/seeds_done.txt
