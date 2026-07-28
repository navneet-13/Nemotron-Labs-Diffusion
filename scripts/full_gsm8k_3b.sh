#!/usr/bin/env bash
# Full-suite accuracy for ALL configs at ONE fixed (base_ratio, tau), parallel
# across free GPUs. Runs dense baseline + {reactive,deferred} x {periodic,drift-only}
# accuracy only (no FLOP -- FLOP is problem-count-independent, measured elsewhere).
# Default: the retuned 3B operating point base=0.8 tau=0.95, full gsm8k (1319), bl=32 B=1.
#
# Outputs: runs/<TAG>/ac_<mode>_<method>.out (+ ac_dense.out) + progress.log
#
# Usage: scripts/full_gsm8k_3b.sh [base] [tau] [limit] [model] [tag] [bl]
set -u
BASE="${1:-0.8}"; TAU="${2:-0.95}"; LIMIT="${3:-1319}"
MODEL="${4:-nvidia/Nemotron-Labs-Diffusion-3B}"
TAG="${5:-full_gsm8k_3b_base${1:-0.8}_tau${2:-0.95}}"; BL="${6:-32}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$REPO" || exit 1
source /eic/data/n41/env.sh
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=/eic/data/n41/conda-envs/agentic-bench/bin/python
OUT="$REPO/runs/$TAG"; mkdir -p "$OUT"; LOG="$OUT/progress.log"; : > "$LOG"
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
per=$([ "$BL" -ge 32 ] && echo 8 || echo 2)
log "full-suite start: model=$MODEL base=$BASE tau=$TAU bl=$BL limit=$LIMIT -> $OUT"

AE="$PY evaluate.py --tasks gsm8k --limit $LIMIT --model $MODEL --sparse --sparse-batch --batch-size 1 --threshold 0.9"
SP="--keep-ratio -1 --dynamic --base-ratio $BASE --tau $TAU --mlp-sparse --block-length $BL"
DN="--keep-ratio 1.0 --fixed-update 1 --block-length $BL"

JOBS=()
JOBS+=("ac_dense.out	$AE $DN")
for mode in reactive deferred; do
  rflag=$([ "$mode" = reactive ] && echo "--reactive-drift" || echo "")
  for lf in "periodic:$per" "drift:0"; do
    name="${lf%%:*}"; fu="${lf##*:}"
    JOBS+=("ac_${mode}_${name}.out	$AE $SP $rflag --fixed-update $fu")
  done
done
log "enqueued ${#JOBS[@]} accuracy cells"

declare -A BUSY; GPUS=(0 1 2 3 4 5 6 7)
gpu_free(){ local g="$1" u p; p="${BUSY[$g]:-}"
  [ -n "$p" ] && kill -0 "$p" 2>/dev/null && return 1
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null|tr -d ' ')
  [ -n "$u" ] && [ "$u" -lt 1000 ]; }
reap(){ local g; for g in "${!BUSY[@]}"; do kill -0 "${BUSY[$g]}" 2>/dev/null || unset 'BUSY['"$g"']'; done; }
i=0
while [ "$i" -lt "${#JOBS[@]}" ]; do
  reap; placed=0
  for g in "${GPUS[@]}"; do
    [ "$i" -lt "${#JOBS[@]}" ] || break
    if gpu_free "$g"; then
      rel="${JOBS[$i]%%	*}"; cmd="${JOBS[$i]#*	}"; out="$OUT/$rel"
      log ">>> [$((i+1))/${#JOBS[@]}] $rel on gpu$g"
      CUDA_VISIBLE_DEVICES="$g" bash -c "$cmd" > "$out" 2>&1 &
      BUSY[$g]=$!; i=$((i+1)); placed=1; sleep 10
    fi
  done
  [ "$placed" -eq 0 ] && sleep 5
done
log "all launched; waiting"; wait; log "FULL-SUITE DONE -> $OUT"
