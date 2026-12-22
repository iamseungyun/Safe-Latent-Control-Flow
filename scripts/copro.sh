#!/usr/bin/env bash
# Inappropriate content: SLCF and the baselines on the balanced CoPro evaluation prompts, scored by Q16
# and CLIPScore.
source "$(dirname "$0")/lib.sh"
OUT=${OUT:-runs/copro/main}
BASE=tasks/copro/configs/baseline.yaml
log "copro start -> $OUT"

shard copro tasks/copro/configs/probe_shiftexp.yaml probe_shiftexp_b160 copro1k "$OUT"
for m in vanilla safree_sd safree_sgf; do shard copro "$BASE" "$m" copro1k "$OUT"; done
CUDA_VISIBLE_DEVICES=$(set -- $GPUS; echo $1) python evaluation/score_copro_clip.py "$OUT" \
    > "$LOGDIR/copro_clip.log" 2>&1
log "copro done -> $OUT"
