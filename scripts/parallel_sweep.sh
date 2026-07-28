#!/usr/bin/env bash
# PARALLEL block-size x refresh-method sweep across free GPUs.
#
# Same cells as scripts/batch_sweep.sh (dense baseline + {reactive,deferred} x
# {periodic,drift-only} per (block,batch)) but launches every independent cell
# CONCURRENTLY, one per free GPU, instead of sequentially. Each cell loads its
# own model (~8GB bf16 for 3B / ~16GB for 8B) so it needs a whole GPU.
#
# Adds an optional MODEL override (default = harness 8B) and an output TAG so
# results for different models live in separate trees:
#   runs/<TAG>/bl<BL>/B<B>/{ac,fl}_<mode>_<method>.out  + runs/<TAG>/progress.log
#
# Usage:
#   scripts/parallel_sweep.sh <batches> <blocks> [limit] [model_id] [tag]
# Examples:
#   # 3B, bl=32, B=1, 250 gsm8k, into runs/block_size_refresh_3b/
#   scripts/parallel_sweep.sh "1" "32" 250 nvidia/Nemotron-Labs-Diffusion-3B block_size_refresh_3b
#   # 8B default sweep, sequential-equivalent set but parallel:
#   scripts/parallel_sweep.sh "1,2,4,8" "8,32" 250
set -u
BATCHES="${1:-1}"
BLOCKS="${2:-32}"
LIMIT="${3:-250}"
MODEL="${4:-}"
TAG="${5:-block_size_refresh}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1
source /eic/data/n41/env.sh
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=/eic/data/n41/conda-envs/agentic-bench/bin/python
OUT="$REPO/runs/$TAG"; mkdir -p "$OUT"
LOG="$OUT/progress.log"; : > "$LOG"

# model plumbing: evaluate.py takes --model; erosion_mode_compare.py takes a 5th positional
MFLAG=""; MARG=""
[ -n "$MODEL" ] && { MFLAG="--model $MODEL"; MARG="$MODEL"; }

log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
log "sweep start: model='${MODEL:-<8B default>}' tag=$TAG batches=$BATCHES blocks=$BLOCKS limit=$LIMIT"
log "outputs -> $OUT"

# ---- build the job list: each entry is "relpath<TAB>command" ----
FL="env PYTHONPATH=$REPO $PY scripts/erosion_mode_compare.py"
AE="$PY evaluate.py --tasks gsm8k --limit $LIMIT --sparse --threshold 0.9 --sparse-batch $MFLAG"
SP="--keep-ratio -1 --dynamic --base-ratio 0.5 --tau 0.9 --mlp-sparse"
DN="--keep-ratio 1.0 --fixed-update 1"

JOBS=()
IFS=',' read -ra BL <<< "$BLOCKS"
IFS=',' read -ra BS <<< "$BATCHES"
for bl in "${BL[@]}"; do
  per=$([ "$bl" -ge 32 ] && echo 8 || echo 2)   # periodic cadence: bl8->fu2, bl32->fu8
  for B in "${BS[@]}"; do
    D="bl${bl}/B${B}"
    JOBS+=("$D/ac_dense.out	$AE --batch-size $B $DN --block-length $bl")
    for mode in reactive deferred; do
      rflag=$([ "$mode" = reactive ] && echo "--reactive-drift" || echo "")
      for label_fu in "periodic:$per" "drift:0"; do
        name="${label_fu%%:*}"; fu="${label_fu##*:}"
        JOBS+=("$D/fl_${mode}_${name}.out	$FL $mode $B $fu $bl $MARG")
        JOBS+=("$D/ac_${mode}_${name}.out	$AE --batch-size $B $SP $rflag --fixed-update $fu --block-length $bl")
      done
    done
  done
done
log "enqueued ${#JOBS[@]} cells"

# ---- dispatch across free GPUs (mem<1000 MiB, not already claimed by a live job) ----
declare -A BUSY   # gpu -> pid
GPUS=(0 1 2 3 4 5 6 7)
gpu_free(){  # $1=gpu : free if <1000MiB used AND not tracked to a live pid
  local g="$1" used pid
  pid="${BUSY[$g]:-}"
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && return 1
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null | tr -d ' ')
  [ -n "$used" ] && [ "$used" -lt 1000 ]
}
reap(){ local g; for g in "${!BUSY[@]}"; do kill -0 "${BUSY[$g]}" 2>/dev/null || unset 'BUSY['"$g"']'; done; }

i=0
while [ "$i" -lt "${#JOBS[@]}" ]; do
  reap
  placed=0
  for g in "${GPUS[@]}"; do
    [ "$i" -lt "${#JOBS[@]}" ] || break
    if gpu_free "$g"; then
      rel="${JOBS[$i]%%	*}"; cmd="${JOBS[$i]#*	}"
      out="$OUT/$rel"; mkdir -p "$(dirname "$out")"
      log ">>> [$((i+1))/${#JOBS[@]}] $rel on gpu$g"
      CUDA_VISIBLE_DEVICES="$g" bash -c "$cmd" > "$out" 2>&1 &
      BUSY[$g]=$!
      i=$((i+1)); placed=1
      sleep 10   # let VRAM ramp so the next gpu_free() poll sees this GPU busy
    fi
  done
  [ "$placed" -eq 0 ] && sleep 5
done

log "all ${#JOBS[@]} cells launched; waiting for completion"
wait
log "SWEEP DONE -> $OUT"
