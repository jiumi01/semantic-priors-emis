#!/usr/bin/env bash
# Budget-convergence sweep for the pretraining comparison.
#
# Purpose: the 24 published pretraining runs all stopped at the 4000-step budget
# (best_step 4000 in 10 of them), so the 6.4% text gain could in principle be a
# truncation artefact. This driver retrains the two conditions of the primary
# comparison at 8000 and 16000 steps, same seeds, same everything else.
#
# Strictly serial: one run at a time on a single GPU. No evaluation in parallel.
set -u
cd "$(dirname "$0")/../.." || exit 1
PY="C:/Users/up/miniconda3/envs/wirenet/python.exe"
LOG="logs/budget_sweep.log"
: > "$LOG"
for STEPS in 8000 16000; do
  for SEED in 0 1 2; do
    for COND in A B; do
      TAG="BUD${STEPS}"
      echo "=== $TAG cond=$COND seed=$SEED $(date -Iseconds) ===" >> "$LOG"
      "$PY" code/train/train_run.py \
        --cond "$COND" --n 4500 --seed "$SEED" \
        --steps "$STEPS" --patience 2000 --eval_steps 250 \
        --lr 0.001 --bs 32 --beta 0.001 --snr 30.0 \
        --exclude_n 50 --exclude_seed 0 --pca_pool 0 \
        --emb_tag clip32 --tag "$TAG" >> "$LOG" 2>&1
      echo "RC=$? $(date -Iseconds)" >> "$LOG"
    done
  done
done
echo "ALL_DONE $(date -Iseconds)" >> "$LOG"
