# Environment Setup — running Nemotron-Labs-Diffusion-8B in sparse mode

How to get a fresh checkout to the point where `evaluate.py --sparse ...` runs. Versions are the
ones these results were measured on (2026-06). For the technique/metrics see
`docs/SPARSE_PORT_IMPLEMENTATION.md`.

## 1. Python env (3.11)

Use conda or venv — Python **3.11** (tested on 3.11.15).

```bash
# conda
conda create -n sparse-dllm python=3.11 -y && conda activate sparse-dllm
# or venv
python3.11 -m venv .venv && source .venv/bin/activate
```

## 2. Install PyTorch with a CUDA-matched wheel (do this FIRST)

torch must be a CUDA build matching your driver. This was measured on **torch 2.9.1 / CUDA 12.8**:

```bash
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

Pick the wheel for your driver if different (`cu124`, `cu121`, …). The code needs a working CUDA
torch ≥ 2.4. Verify:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# -> 2.9.1 12.8 True
```

> If `torch.cuda.is_available()` is `False`, you installed a CPU/mismatched wheel — reinstall with the
> correct `--index-url`. (This was the #1 setup gotcha historically.)

## 3. Install the rest

```bash
pip install -r requirements.txt        # transformers, datasets, tokenizers, etc. (pinned)
pip install -r requirements-dev.txt    # pytest + test deps (optional, for running tests)
```

## 4. Model weights (Hugging Face)

The runner pulls `nvidia/Nemotron-Labs-Diffusion-8B` from HF on first use (~16 GB in bf16). If the
repo is gated, authenticate once:

```bash
huggingface-cli login        # or: export HF_TOKEN=...
```

To control where the ~16 GB cache lands (avoid filling `$HOME`):

```bash
export HF_HOME=/big/scratch/hf_cache    # weights + hub cache go here
```

**Hardware:** fits on a single 23 GB GPU in bf16 (~16–18 GB). fp32 (~32 GB) OOMs — the loader already
loads natively in bf16 (`from_pretrained(..., torch_dtype=...)`), so don't change that.

## 5. Verify

```bash
# CPU unit tests (fast, no GPU): 65 pass, 1 gpu deselected
CUDA_VISIBLE_DEVICES="" python -m pytest tests/ -m "not gpu" -q

# a small sparse eval on GPU 0 (deferred drift + delta-cache MLP)
CUDA_VISIBLE_DEVICES=0 python evaluate.py --tasks gsm8k --limit 20 --sparse --keep-ratio -1 \
  --dynamic --base-ratio 0.5 --tau 0.9 --mlp-sparse --block-length 32 --threshold 0.9 \
  --sparse-batch --batch-size 4
```

## 6. Gotchas (load-bearing)

- **`scripts/*.py` need `PYTHONPATH=<repo-root>`** (they import `sparse_port`, but live in `scripts/`):
  `PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 python scripts/erosion_mode_compare.py deferred 4 8 32`.
  `evaluate.py` is at the root and does not need this.
- **`git commit --no-verify`** — a repo commit hook can hang; bypass it.
- **bf16 load only** — see §4; never `.to(device).to(fp32)`.

## 7. Optional: cache redirect for shared / full-home machines

On a machine where `$HOME` is small/full, redirect all caches/tmp to scratch by sourcing a small env
file before runs (this is machine-specific and NOT part of the repo). Example contents:

```bash
export EIC=/big/scratch
export HF_HOME="$EIC/hf_cache"          # do NOT set TRANSFORMERS_CACHE or HF_HUB_OFFLINE=1 (break loading)
export XDG_CACHE_HOME="$EIC/.cache"
export PIP_CACHE_DIR="$EIC/.cache/pip"
export TORCH_HOME="$EIC/.cache/torch"
export TRITON_CACHE_DIR="$EIC/.cache/triton"
export TMPDIR="$EIC/tmp"
```

Then `source that_file && python evaluate.py ...`. (On the dev machine this lived at
`/eic/data/n41/env.sh`.)

## Run reference

| goal | command |
|---|---|
| accuracy + throughput | `python evaluate.py --sparse --keep-ratio -1 --dynamic --base-ratio 0.5 --tau 0.9 --mlp-sparse --block-length 32 --threshold 0.9 --sparse-batch --batch-size N [--reactive-drift] [--fixed-update K] --tasks gsm8k --limit 250` |
| FLOP / ratios per cell | `PYTHONPATH=$PWD python scripts/erosion_mode_compare.py <reactive\|deferred> <B> <fixed_update> <block_length>` |
| step decomposition | `PYTHONPATH=$PWD python scripts/step_decomposition.py <reactive\|deferred\|dense> <B> <fixed_update> <block_length>` |

Dense baseline = `--keep-ratio 1.0 --fixed-update 1` (no `--dynamic`/`--mlp-sparse`) — exact-dense via
the same harness.
