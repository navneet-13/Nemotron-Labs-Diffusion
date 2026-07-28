#!/usr/bin/env bash
# Hyperparameter retune for a model that over-prunes under the 8B-tuned defaults
# (tau=0.9, base_ratio=0.5). Sweeps base_ratio x tau for ONE drift-mode/refresh
# config (default: deferred periodic fu=8), running accuracy (250) + FLOP per cell
# in parallel across free GPUs. Higher base_ratio -> keep more neurons; higher tau
# -> refresh sooner. Goal: recover accuracy at a modest FLOP saving.
#
# Outputs: runs/<TAG>/base<B>_tau<T>/{ac,fl}.out  + runs/<TAG>/progress.log
#
# Usage: scripts/tune_3b.sh [bases] [taus] [limit] [model] [tag] [mode] [fu] [bl]
#   scripts/tune_3b.sh "0.6,0.7,0.8,0.9" "0.9,0.95" 250 nvidia/Nemotron-Labs-Diffusion-3B tune_3b deferred 8 32
set -u
BASES="${1:-0.6,0.7,0.8,0.9}"
TAUS="${2:-0.9,0.95}"
LIMIT="${3:-250}"
MODEL="${4:-nvidia/Nemotron-Labs-Diffusion-3B}"
TAG="${5:-tune_3b}"
MODE="${6:-deferred}"      # deferred | reactive
FU="${7:-8}"              # 8=periodic, 0=drift-only (bl=32)
BL="${8:-32}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$REPO" || exit 1
source /eic/data/n41/env.sh
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=/eic/data/n41/conda-envs/agentic-bench/bin/python
OUT="$REPO/runs/$TAG"; mkdir -p "$OUT"; LOG="$OUT/progress.log"; : > "$LOG"
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
rflag=$([ "$MODE" = reactive ] && echo "--reactive-drift" || echo "")
log "tune start: model=$MODEL mode=$MODE fu=$FU bl=$BL bases=$BASES taus=$TAUS limit=$LIMIT -> $OUT"

# ---- build jobs: for each (base,tau) one accuracy + one FLOP cell ----
JOBS=()
IFS=',' read -ra BA <<< "$BASES"; IFS=',' read -ra TA <<< "$TAUS"
for base in "${BA[@]}"; do for tau in "${TA[@]}"; do
  D="base${base}_tau${tau}"
  ACMD="$PY evaluate.py --tasks gsm8k --limit $LIMIT --model $MODEL --sparse --sparse-batch --batch-size 1 \
--threshold 0.9 --keep-ratio -1 --dynamic --base-ratio $base --tau $tau --mlp-sparse $rflag \
--fixed-update $FU --block-length $BL"
  FCMD="env TUNE_BASE=$base TUNE_TAU=$tau PYTHONPATH=$REPO $PY scripts/erosion_mode_compare.py $MODE 1 $FU $BL $MODEL"
  JOBS+=("$D/ac.out	$ACMD")
  JOBS+=("$D/fl.out	$FCMD")
done; done
log "enqueued ${#JOBS[@]} cells (${#BA[@]}x${#TA[@]} grid x {acc,flop})"

# ---- dispatch across free GPUs (mem<1000, not already claimed by a live job) ----
declare -A BUSY; GPUS=(0 1 2 3 4 5 6 7)
gpu_free(){ local g="$1" used pid; pid="${BUSY[$g]:-}"
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && return 1
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null|tr -d ' ')
  [ -n "$used" ] && [ "$used" -lt 1000 ]; }
reap(){ local g; for g in "${!BUSY[@]}"; do kill -0 "${BUSY[$g]}" 2>/dev/null || unset 'BUSY['"$g"']'; done; }
i=0
while [ "$i" -lt "${#JOBS[@]}" ]; do
  reap; placed=0
  for g in "${GPUS[@]}"; do
    [ "$i" -lt "${#JOBS[@]}" ] || break
    if gpu_free "$g"; then
      rel="${JOBS[$i]%%	*}"; cmd="${JOBS[$i]#*	}"; out="$OUT/$rel"; mkdir -p "$(dirname "$out")"
      log ">>> [$((i+1))/${#JOBS[@]}] $rel on gpu$g"
      CUDA_VISIBLE_DEVICES="$g" bash -c "$cmd" > "$out" 2>&1 &
      BUSY[$g]=$!; i=$((i+1)); placed=1; sleep 10
    fi
  done
  [ "$placed" -eq 0 ] && sleep 5
done
log "all ${#JOBS[@]} cells launched; waiting"; wait; log "TUNE DONE -> $OUT"
