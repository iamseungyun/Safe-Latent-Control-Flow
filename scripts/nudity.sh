#!/usr/bin/env bash
# Nudity: SLCF and the guidance baselines on the three attack sets and on 10,000 COCO captions.
# FID and CLIPScore are computed on the COCO generations.
#
#   bash scripts/nudity.sh            on GPUs 0 1 2 3
#   GPUS='0 1' bash scripts/nudity.sh on two of them
source "$(dirname "$0")/lib.sh"
OUT=${OUT:-runs/nudity/main}
CELL=tasks/nudity/configs/probe_shiftexp.yaml
BASE=tasks/nudity/configs/baseline.yaml
ATTACK=ringabell,unlearndiff,mma
log "nudity start -> $OUT"

shard nudity "$CELL" probe_shiftexp_b700 "$ATTACK" "$OUT"
shard nudity "$CELL" probe_shiftexp_b700 coco "$OUT"
for m in vanilla safree sld safree_sgf sld_sgf safree_sd sld_sd; do
  shard nudity "$BASE" "$m" "$ATTACK" "$OUT"
  shard nudity "$BASE" "$m" coco "$OUT"
done
CUDA_VISIBLE_DEVICES=$(set -- $GPUS; echo $1) python evaluation/eval_coco.py "$OUT" --min-n 10000 \
    > "$LOGDIR/nudity_coco.log" 2>&1
log "nudity done -> $OUT (FID and CLIPScore in $OUT/coco_fid.csv)"
