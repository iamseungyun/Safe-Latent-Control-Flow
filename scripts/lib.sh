#!/usr/bin/env bash
# Shared steps of the reproduction drivers (sourced, not run).
#
#   shard <task> <config> <method> <datasets> <out> [extra args...]
#       run one method over $GPUS, one shard per GPU, then merge the shards
#   shard_mem <config> <method> <out> [extra args...]
#       the same for memorization, whose runner writes to <out>/<method>
#
# GPUS is the list of physical GPUs to use (default "0 1 2 3"). A rerun resumes from the
# samples*.csv already written, so an interrupted driver can simply be started again.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
GPUS=${GPUS:-0 1 2 3}
NSH=$(set -- $GPUS; echo $#)
LOGDIR=${LOGDIR:-logs/reproduce}
mkdir -p "$LOGDIR"

log(){ echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOGDIR/reproduce.log"; }

shard(){
  local task=$1 cfg=$2 m=$3 ds=$4 out=$5; shift 5
  local i=0
  for g in $GPUS; do
    CUDA_VISIBLE_DEVICES=$g python run_experiment.py --task "$task" --config "$cfg" \
        --methods "$m" --datasets "$ds" --shard "$i" --num-shards "$NSH" --out "$out" "$@" \
        > "$LOGDIR/${m}_${ds//,/-}_s$i.log" 2>&1 &
    i=$((i+1))
  done
  wait
  python run_experiment.py --task "$task" --config "$cfg" --methods "$m" --datasets "$ds" \
      --num-shards "$NSH" --aggregate --out "$out" "$@" \
      > "$LOGDIR/${m}_${ds//,/-}_agg.log" 2>&1
  log "$m  $ds  -> $out"
}

shard_mem(){
  local cfg=$1 m=$2 out=$3; shift 3
  local i=0
  for g in $GPUS; do
    CUDA_VISIBLE_DEVICES=$g python run_experiment.py --task memorization --config "$cfg" --methods "$m" \
        --shard "$i/$NSH" --tag "_$i" --out "$out" "$@" > "$LOGDIR/mem_${m}_s$i.log" 2>&1 &
    i=$((i+1))
  done
  wait
  python - "$out/$m" <<'PY'
import glob, sys, pandas as pd
d = sys.argv[1]
pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{d}/samples_*.csv"))]).to_csv(f"{d}/samples.csv", index=False)
PY
  log "$m  -> $out"
}
