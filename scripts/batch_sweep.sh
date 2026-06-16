#!/usr/bin/env bash
# Block-size x refresh-method sweep at one or more batch sizes.
# Produces the per-cell FLOP (erosion_mode_compare.py) + accuracy (evaluate.py)
# numbers that populate docs/block_size_and_refresh_study.md.
#
# Everything lives in the worktree: outputs land under runs/<tag>/ here, NOT in
# /eic scratch. (Only the HF model cache goes to /eic, via env.sh, because $HOME
# is full.) One process per cell, free-GPU auto-pick -> no OOM races, and it
# coexists with other users' GPU jobs.
#
# Usage:
#   scripts/batch_sweep.sh "8"        "8,32"   [LIMIT=250]
#   scripts/batch_sweep.sh "1,2,4,8"  "8,32"   250
#                           ^batches  ^blocks  ^accuracy problems
set -u
BATCHES="${1:-8}"
BLOCKS="${2:-8,32}"
LIMIT="${3:-250}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1
source /eic/data/n41/env.sh
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=/eic/data/n41/conda-envs/agentic-bench/bin/python
OUT="$REPO/runs/block_size_refresh"; mkdir -p "$OUT"
LOG="$OUT/progress.log"; : > "$LOG"
echo "outputs -> $OUT (per cell: bl<BL>/B<B>/{ac,fl}_<mode>_<method>.out)"

# first GPU with <1000 MiB used (skips external jobs + the cell we just ran)
pick_free_gpu() {
  local i g used
  for i in $(seq 1 200); do
    for g in 0 1 2 3 4 5 6 7; do
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null | tr -d ' ')
      [ -n "$used" ] && [ "$used" -lt 1000 ] && { echo "$g"; return 0; }
    done
    sleep 3
  done
  echo 0
}
run() {  # run <out-path-relative-to-OUT> <cmd...>
  local rel="$1"; shift
  local out="$OUT/$rel"; mkdir -p "$(dirname "$out")"
  local g; g=$(pick_free_gpu)
  echo "[$(date +%H:%M:%S)] >>> $rel on gpu$g" | tee -a "$LOG"
  CUDA_VISIBLE_DEVICES=$g "$@" > "$out" 2>&1
  echo "[$(date +%H:%M:%S)] <<< $rel exit=$?" | tee -a "$LOG"
  sleep 8
}

FL=(env PYTHONPATH="$REPO" "$PY" scripts/erosion_mode_compare.py)
AE=("$PY" evaluate.py --tasks gsm8k --limit "$LIMIT" --sparse --threshold 0.9 --sparse-batch)
SP=(--keep-ratio -1 --dynamic --base-ratio 0.5 --tau 0.9 --mlp-sparse)
DN=(--keep-ratio 1.0 --fixed-update 1)

IFS=',' read -ra BL <<< "$BLOCKS"
IFS=',' read -ra BS <<< "$BATCHES"
for bl in "${BL[@]}"; do
  per=$([ "$bl" -ge 32 ] && echo 8 || echo 2)   # periodic cadence: bl8->fu2, bl32->fu8
  for B in "${BS[@]}"; do
    D="bl${bl}/B${B}"   # cell dir under runs/block_size_refresh/
    # dense baseline (accuracy only; FLOP is 0 by definition)
    run "$D/ac_dense.out"                   "${AE[@]}" --batch-size "$B" "${DN[@]}" --block-length "$bl"
    for mode in reactive deferred; do
      rflag=$([ "$mode" = reactive ] && echo "--reactive-drift" || echo "")
      for label_fu in "periodic:$per" "drift:0"; do
        name="${label_fu%%:*}"; fu="${label_fu##*:}"
        run "$D/fl_${mode}_${name}.out" "${FL[@]}" "$mode" "$B" "$fu" "$bl"
        run "$D/ac_${mode}_${name}.out" "${AE[@]}" --batch-size "$B" "${SP[@]}" $rflag --fixed-update "$fu" --block-length "$bl"
      done
    done
  done
done
echo "[$(date +%H:%M:%S)] SWEEP DONE -> $OUT" | tee -a "$LOG"
