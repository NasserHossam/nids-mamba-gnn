#!/usr/bin/env bash
# Required supervised runs, in order of cost. Logs go to results/supervised/logs/.
set -u
PY=./nids-env/Scripts/python.exe
LOG=results/supervised/logs
$PY -m scripts.make_synth --steps 3000 > $LOG/make_synth.log 2>&1
for arm in none weights smote gan; do $PY -m scripts.run_supervised --model mlp --arm $arm > $LOG/mlp_$arm.log 2>&1; done
for m in gnn transformer mamba vmamba; do
  for arm in none gan; do $PY -m scripts.run_supervised --model $m --arm $arm > $LOG/${m}_$arm.log 2>&1; done
done
echo ALL_DONE > $LOG/done.txt
