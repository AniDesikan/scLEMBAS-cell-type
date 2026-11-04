#!/usr/bin/env bash
# Run every config in a queue file, N at a time, one log per run.
#   bash scripts/run_queue.sh configs/kang/queue.txt 6
# Runs whose run_info.json exists are skipped by kang_edge_run.py, so the queue can be restarted.
set -u
QUEUE=$1; N=${2:-6}
REPO=$(cd "$(dirname "$0")/.." && pwd)
LOGDIR=${LOGDIR:-$HOME/sclembas_rep/edge_results/logs}
mkdir -p "$LOGDIR"
grep -v '^\s*$' "$QUEUE" | xargs -P "$N" -I{} bash -c \
  'cfg={}; name=$(basename "$cfg" .yaml); echo "$(date -Is) start $name"; \
   python '"$REPO"'/scripts/kang_edge_run.py --config '"$REPO"'/"$cfg" > '"$LOGDIR"'/"$name".log 2>&1; \
   echo "$(date -Is) end $name exit=$?"'
