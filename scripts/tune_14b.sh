#!/usr/bin/env bash
# 14B hyperparameter search: like tune_3b.sh but each cell is SHARDED across a PAIR
# of GPUs (14B bf16 ~27GB > one 23GB card) via --device-map auto. 2 GPUs/cell so up
# to 4 cells run in parallel on an 8-GPU box. Sweeps base_ratio x tau for one
# drift-mode/refresh config (default deferred periodic fu=8), acc(250)+FLOP per cell.
#
# Outputs: runs/<TAG>/base<B>_tau<T>/{ac,fl}.out + progress.log
# Usage: scripts/tune_14b.sh [bases] [taus] [limit] [model] [tag] [mode] [fu] [bl]
set -u
BASES="${1:-0.5,0.6,0.7}"; TAUS="${2:-0.9,0.95}"; LIMIT="${3:-250}"
MODEL="${4:-nvidia/Nemotron-Labs-Diffusion-14B}"; TAG="${5:-tune_14b}"
MODE="${6:-deferred}"; FU="${7:-8}"; BL="${8:-32}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$REPO" || exit 1
source /eic/data/n41/env.sh
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=/eic/data/n41/conda-envs/agentic-bench/bin/python
OUT="$REPO/runs/$TAG"; mkdir -p "$OUT"; LOG="$OUT/progress.log"; : > "$LOG"
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
rflag=$([ "$MODE" = reactive ] && echo "--reactive-drift" || echo "")
log "14B tune start: model=$MODEL mode=$MODE fu=$FU bl=$BL bases=$BASES taus=$TAUS limit=$LIMIT -> $OUT"

# jobs: per (base,tau) an accuracy cell (evaluate --device-map auto) + a FLOP cell
# (TUNE_DEVICE_MAP=auto -> load_model device_map). CUDA_VISIBLE_DEVICES=<pair> per cell.
JOBS=()
IFS=',' read -ra BA <<< "$BASES"; IFS=',' read -ra TA <<< "$TAUS"
for base in "${BA[@]}"; do for tau in "${TA[@]}"; do
  D="base${base}_tau${tau}"
  ACMD="$PY evaluate.py --tasks gsm8k --limit $LIMIT --model $MODEL --device-map auto --sparse --sparse-batch \
--batch-size 1 --threshold 0.9 --keep-ratio -1 --dynamic --base-ratio $base --tau $tau --mlp-sparse $rflag \
--fixed-update $FU --block-length $BL"
  FCMD="env TUNE_BASE=$base TUNE_TAU=$tau TUNE_DEVICE_MAP=auto PYTHONPATH=$REPO $PY scripts/erosion_mode_compare.py $MODE 1 $FU $BL $MODEL"
  JOBS+=("$D/ac.out	$ACMD")
  JOBS+=("$D/fl.out	$FCMD")
done; done
log "enqueued ${#JOBS[@]} cells (${#BA[@]}x${#TA[@]} grid x {acc,flop}); 2 GPUs each"

# dispatch: each cell claims a PAIR of free GPUs (mem<1000, unclaimed by a live job)
declare -A BUSY; GPUS=(0 1 2 3 4 5 6 7)
free_list(){ local g u p out=(); for g in "${GPUS[@]}"; do
    p="${BUSY[$g]:-}"; { [ -n "$p" ] && kill -0 "$p" 2>/dev/null; } && continue
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null|tr -d ' ')
    [ -n "$u" ] && [ "$u" -lt 1000 ] && out+=("$g"); done; echo "${out[*]}"; }
reap(){ local g; for g in "${!BUSY[@]}"; do kill -0 "${BUSY[$g]}" 2>/dev/null || unset 'BUSY['"$g"']'; done; }
i=0
while [ "$i" -lt "${#JOBS[@]}" ]; do
  reap
  read -ra FREE <<< "$(free_list)"
  if [ "${#FREE[@]}" -ge 2 ]; then
    g1="${FREE[0]}"; g2="${FREE[1]}"
    rel="${JOBS[$i]%%	*}"; cmd="${JOBS[$i]#*	}"; out="$OUT/$rel"; mkdir -p "$(dirname "$out")"
    log ">>> [$((i+1))/${#JOBS[@]}] $rel on gpu$g1,$g2"
    CUDA_VISIBLE_DEVICES="$g1,$g2" bash -c "$cmd" > "$out" 2>&1 &
    pid=$!; BUSY[$g1]=$pid; BUSY[$g2]=$pid; i=$((i+1)); sleep 15
  else
    sleep 8
  fi
done
log "all ${#JOBS[@]} cells launched; waiting"; wait; log "14B TUNE DONE -> $OUT"
