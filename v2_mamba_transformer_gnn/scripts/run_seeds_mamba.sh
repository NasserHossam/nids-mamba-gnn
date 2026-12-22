#!/bin/sh
# Extra seeds for Time-Series Mamba and Vision Mamba (slow on CPU: ~3.5 h per seed).
for m in mamba vmamba; do for s in 12 13; do for arm in none gan; do
  python -m scripts.run_supervised --model $m --arm $arm --seed $s > results/supervised/logs/${m}_${arm}_s$s.log 2>&1
done; done; done
echo done > results/supervised/logs/seeds_mamba_done.txt
