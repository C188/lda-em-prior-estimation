#!/bin/bash
# End-to-end reproduction script for the full experimental pipeline (CPU, xargs-parallel).
#
# Prerequisites:
#   1. Extracted MedMNIST+ features in $FEATS_DIR (see features/ scripts).
#   2. Python environment with requirements.txt installed.
#
# Usage:
#   FEATS_DIR=/path/to/feats OUT_DIR=./reproduced_results WORKERS=16 bash experiments/launch_all.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONWARNINGS=ignore

export PYTHON="${PYTHON:-python3}"
WORKERS="${WORKERS:-16}"
export FEATS_DIR="${FEATS_DIR:-$REPO_ROOT/data/feats}"
export OUT_DIR="${OUT_DIR:-$REPO_ROOT/reproduced_results}"

mkdir -p "$OUT_DIR"

echo "=== [1/5] Confirmation run: 6 tasks x K{5,10} x seeds 35-64 ==="
for t in organc blood derma pneumonia retina breast; do
  for K in 5 10; do
    for s in $(seq 35 64); do
      echo "$t $K $s"
    done
  done
done | xargs -P "$WORKERS" -L 1 bash -c '
  f="$OUT_DIR/confirmation/per_pool/rows_$0_K$1_s$2.csv"
  [ -f "$f" ] || "$PYTHON" -m experiments.run_confirm "$0" "$1" "$2"
'
"$PYTHON" -m experiments.analyze_confirm

echo "=== [2/5] Follow-up experiments (E1-E6): 6 tasks x K{5,10,20} x seeds 35-64 ==="
for t in organc derma retina blood pneumonia breast; do
  for K in 5 10 20; do
    for s in $(seq 35 64); do
      echo "$t $K $s"
    done
  done
done | xargs -P "$WORKERS" -L 1 bash -c '
  f="$OUT_DIR/followups/per_pool/rows_$0_K$1_s$2.csv"
  [ -f "$f" ] || "$PYTHON" -m experiments.run_followups "$0" "$1" "$2"
'
"$PYTHON" -m experiments.analyze_followups

echo "=== [3/5] Revision experiments (R1-R10): 6 tasks x K{5,10} x seeds 15-64 ==="
for s in $(seq 64 -1 15); do
  for t in organc derma blood retina pneumonia breast; do
    for K in 5 10; do
      echo "$t $K $s"
    done
  done
done | xargs -P "$WORKERS" -L 1 bash -c '
  f="$OUT_DIR/revision/per_pool_priors/r_$0_K$1_s$2.npz"
  [ -f "$f" ] || "$PYTHON" -m experiments.run_revision "$0" "$1" "$2"
'
"$PYTHON" -m experiments.analyze_revision

echo "=== [4/5] Downstream regret experiment (R11): 6 tasks x K{5,10} x seeds 35-64 ==="
for t in organc derma blood retina pneumonia breast; do
  for K in 5 10; do
    for s in $(seq 35 64); do
      echo "$t $K $s"
    done
  done
done | xargs -P "$WORKERS" -L 1 bash -c '
  f="$OUT_DIR/downstream/per_pool/d_$0_K$1_s$2.csv"
  [ -f "$f" ] || "$PYTHON" -m experiments.run_downstream "$0" "$1" "$2"
'
"$PYTHON" -m experiments.analyze_downstream

echo "=== [5/5] All experiments and analyses complete. Outputs in: $OUT_DIR ==="
