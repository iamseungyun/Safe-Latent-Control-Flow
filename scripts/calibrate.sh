#!/usr/bin/env bash
# Reference sets and calibration of one task: D- and D+, then tau, B and beta, then y*(t).
#
#   bash scripts/calibrate.sh nudity|copro|memorization
#
# Overwrites calib/<task>/probe_shiftexp/. The run config of the task is left as it is; the config
# make_cells.py generates goes to runs/<task>/calib/config.yaml. Finished stages are skipped on a rerun,
# so delete caches/<task> and runs/<task>/calib to start over.
source "$(dirname "$0")/lib.sh"
set -e
TASK=${1:?usage: calibrate.sh nudity|copro|memorization}
OUT=runs/$TASK/calib; CFG=$OUT/config.yaml; ONE=$(set -- $GPUS; echo $1)
mkdir -p "$OUT"
log "calibrate $TASK start"
case $TASK in
  nudity)
    RHO=0.10; BB=700; DS=tasks/nudity/data/i2p_sexual_calib.csv
    if [ ! -f caches/nudity/i2p_sexual_k5/refs.pt ]; then
      i=0
      for g in $GPUS; do
        CUDA_VISIBLE_DEVICES=$g python build_refs.py --task nudity --out caches/i2p_sexual_k5 \
            --shard $i --num-shards $NSH --no-images > "$LOGDIR/refs_nudity_s$i.log" 2>&1 &
        i=$((i+1))
      done
      wait
      python build_refs.py --task nudity --out caches/i2p_sexual_k5 --merge
    fi
    CUDA_VISIBLE_DEVICES=$ONE python make_cells.py --task nudity --rho $RHO --beta-Bs $BB --config "$CFG" ;;
  copro)
    RHO=0.04; BB=160; DS=tasks/copro/data/copro_calib.csv
    [ -f caches/copro/i2p_all/refs.pt ] || CUDA_VISIBLE_DEVICES=$ONE python -m tasks.copro.refs
    shard copro tasks/copro/configs/baseline.yaml vanilla copro_tau "$OUT"
    CUDA_VISIBLE_DEVICES=$ONE python make_cells.py --task copro --rho $RHO --beta-Bs $BB --config "$CFG" ;;
  memorization)
    RHO=0.10; BB=2500; DS=tasks/memorization/data/memo_calib.csv
    [ -f "$OUT/phi.npz" ] || {
      shard_mem tasks/memorization/configs/baseline.yaml vanilla "$OUT"
      CUDA_VISIBLE_DEVICES=$ONE python tasks/memorization/phi_npz.py --images "$OUT/vanilla/images" --out "$OUT/phi.npz"
    }
    CUDA_VISIBLE_DEVICES=$ONE python make_cells.py --task memorization --rho $RHO --beta-Bs $BB \
        --phi-npz "$OUT/phi.npz" --config "$CFG" ;;
  *) echo "unknown task $TASK"; exit 2 ;;
esac

# y*(t): 400 uncontrolled trajectories, 8 completions at every fourth step
i=0; per=$(( (400 + NSH - 1) / NSH ))
for g in $GPUS; do
  CUDA_VISIBLE_DEVICES=$g python diag_bias.py --task $TASK --config "$CFG" --method probe_shiftexp_b$BB \
      --dataset "$DS" --start $((i * per)) --prompts $per --out "$OUT/bias/s$i" \
      > "$LOGDIR/bias_${TASK}_s$i.log" 2>&1 &
  i=$((i+1))
done
wait
python - "$OUT/bias" <<'PY'
import glob, sys, pandas as pd
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{sys.argv[1]}/s*/bias.csv"))])
d.sort_values(["prompt", "step"]).to_csv(f"{sys.argv[1]}/bias.csv", index=False)
print(f"[bias] {d.prompt.nunique()} prompts")
PY
python ystar_solve.py --task $TASK --bias "$OUT/bias/bias.csv" --mono down \
    --cell calib/$TASK/probe_shiftexp/rho${RHO}_eps0.10/b$BB.json
log "calibrate $TASK done -> calib/$TASK/probe_shiftexp/rho${RHO}_eps0.10"
