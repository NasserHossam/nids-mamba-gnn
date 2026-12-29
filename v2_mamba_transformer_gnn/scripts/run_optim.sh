#!/bin/sh
# Deeper MLP and optimizer comparison. Picks on validation, on both splits, over 3 seeds.
# Needs both pools (scripts.build_pool, with and without --split time). Finished runs are reused, so it
# can be stopped and restarted.
set -e
for split in random time; do
  python -m scripts.tune_optimizers --split $split --model mlp_deep --seeds 11,12,13
  python -m scripts.tune_optimizers --split $split --model mlp_deep --seeds 11,12,13 \
    --optimizers adamw,lion --schedulers cosine -- --ema 0.999 --label-smoothing 0.05
done
