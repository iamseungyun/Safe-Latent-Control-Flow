#!/usr/bin/env bash
# Memorization: SLCF and the baselines on the 9,469 Imagenette prompts, scored by SSCD retrieval, FID,
# CLIPScore and the aesthetic score.
source "$(dirname "$0")/lib.sh"
OUT=${OUT:-runs/memorization/main}
BASE=tasks/memorization/configs/baseline.yaml
log "memorization start -> $OUT"

shard_mem tasks/memorization/configs/probe_shiftexp.yaml probe_shiftexp_b2500 "$OUT"
for m in vanilla safe_denoiser sgf; do shard_mem "$BASE" "$m" "$OUT"; done
DIRS=(); for m in vanilla safe_denoiser sgf probe_shiftexp_b2500; do DIRS+=("$m=$OUT/$m/images"); done
CUDA_VISIBLE_DEVICES=$(set -- $GPUS; echo $1) python evaluation/eval_memorization.py --dirs "${DIRS[@]}" \
    --out "$OUT/scores.csv" > "$LOGDIR/memorization_eval.log" 2>&1
log "memorization done -> $OUT/scores.csv"
