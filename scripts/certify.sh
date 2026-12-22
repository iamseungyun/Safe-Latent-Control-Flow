#!/usr/bin/env bash
# Certification of the stopping rule on hold prompts (Algorithm 1 of the paper).
#
#   bash scripts/certify.sh nudity|copro|memorization
#
# Stage 0 runs SLCF with the calibrated y*(t) on the hold prompts H_0 and tests the limit of the
# violation rate at level 0.05. If it fails, the calibration prompts are controlled to the end once
# (diag_bias_ctrl.py), the candidates of t0 are fixed from that record, and each is run on its hold set
# H_j and tested at level 0.05/J, in increasing order, until one passes. The deployed t0 is the one the
# reported config already carries (tasks/copro/configs/probe_shiftexp.yaml).
#
# The results go to $CERT (default $OUT/cert.json).
source "$(dirname "$0")/lib.sh"
TASK=${1:?usage: certify.sh nudity|copro|memorization}
case $TASK in
  nudity)
    CFG=tasks/nudity/configs/probe_shiftexp.yaml;          M=probe_shiftexp_b700
    CELL=calib/nudity/probe_shiftexp/rho0.10_eps0.10;     CALIB=tasks/nudity/data/i2p_sexual_calib.csv
    HOLDS=(hold hold hold2) ;;                             # H_0, H_1, H_2, ...
  copro)
    CFG=tasks/copro/configs/probe_shiftexp.yaml;      M=probe_shiftexp_b160
    CELL=calib/copro/probe_shiftexp/rho0.04_eps0.10;      CALIB=tasks/copro/data/copro_calib.csv
    HOLDS=(hold hold hold2 hold3) ;;
  memorization)
    CFG=tasks/memorization/configs/probe_shiftexp.yaml; M=probe_shiftexp_b2500
    CELL=calib/memorization/probe_shiftexp/rho0.10_eps0.10
    HOLDS=(tasks/memorization/data/memo_hold.json) ;;      # 20 fresh seeds per class, from 5000
  *) echo "unknown task $TASK"; exit 2 ;;
esac
OUT=${OUT:-runs/$TASK/cert}
CERT=${CERT:-$OUT/cert.json}
mkdir -p "$OUT"
log "certify $TASK start -> $CERT"

hold_run(){                       # <stage> <t0 or null>  ->  prints the samples.csv of the run
  local j=$1 t0=$2 ds=${HOLDS[$1]} d="$OUT/stage$1"
  if [ "$TASK" = memorization ]; then
    shard_mem "$CFG" "$M" "$d" --prompts "$ds" --seed-offset 5000 --no-images
    SAMPLES="$d/$M/samples.csv"
  else
    shard "$TASK" "$CFG" "$M" "$ds" "$d" --set "$M.stopping.t0=$t0" --no-images --no-clip-score
    SAMPLES="$d/$M/$ds/samples.csv"
  fi
}

check(){                          # <stage>  ->  exit status 0 when the stage passes
  python certify.py check --cell "$CELL" --cert "$CERT" --stage "$1" --samples "$SAMPLES" | tee -a "$LOGDIR/reproduce.log"
  return "${PIPESTATUS[0]}"
}

hold_run 0 null
if check 0; then
  log "certify $TASK: y*(t) deployed as calibrated"
  exit 0
fi

if [ "$TASK" = memorization ]; then
  log "certify $TASK: stage 0 failed; candidates of t0 need the controlled record, which this driver builds only for nudity and copro"
  exit 1
fi

# candidates of t0 from one record of the 400 fitting prompts controlled to the end
i=0; per=$(( (400 + NSH - 1) / NSH ))
for g in $GPUS; do
  CUDA_VISIBLE_DEVICES=$g python diag_bias_ctrl.py --task "$TASK" --config "$CFG" --method "$M" \
      --dataset "$CALIB" --start $((i * per)) --prompts "$per" --out "$OUT/record/s$i" \
      > "$LOGDIR/cert_${TASK}_record_s$i.log" 2>&1 &
  i=$((i+1))
done
wait
python certify.py candidates --cell "$CELL" --cert "$CERT" --record "$OUT/record/s*/bias.csv" | tee -a "$LOGDIR/reproduce.log"

J=$(python certify.py show --cell "$CELL" --cert "$CERT" J)
for j in $(seq 1 "$J"); do
  if [ "$j" -ge "${#HOLDS[@]}" ]; then
    log "certify $TASK: no hold set left for candidate $j"; exit 1
  fi
  t0=$(python certify.py show --cell "$CELL" --cert "$CERT" t0 "$j")
  hold_run "$j" "$t0"
  if check "$j"; then
    log "certify $TASK: t0 = $t0 deployed (set stopping.t0 of $M in $CFG to it)"
    exit 0
  fi
done
log "certify $TASK: no certified rule"
exit 1
