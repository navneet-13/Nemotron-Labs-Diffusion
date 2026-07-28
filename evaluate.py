#!/usr/bin/env python3
"""One-file evaluator for Nemotron-Labs-Diffusion.

No server. No SLURM. No eval-framework dependency. One Python process:
    1. Load the HF model + tokenizer once.
    2. Iterate over benchmark datasets via `datasets.load_dataset`.
    3. Call the right `model.X_generate` for the chosen --mode.
    4. Score with an inline task-specific extractor.
    5. Print a per-task pass@1 + TPF table.

    pip install torch transformers datasets peft         # peft only for --lora

    # Smoke (50 problems, ~5 min on 1× H100)
    python evaluate.py --mode dlm --tasks gsm8k --limit 50

    # Full gsm8k (1319 problems), each mode
    python evaluate.py --mode ar           --tasks gsm8k
    python evaluate.py --mode dlm          --tasks gsm8k
    python evaluate.py --mode linear_spec  --tasks gsm8k
    python evaluate.py --mode linear_spec  --tasks gsm8k --lora       # + bundled LoRA draft

    # Multiple tasks in one run
    python evaluate.py --mode dlm --tasks gsm8k,math-500

Supported tasks (extend with TASKS dict below):
    gsm8k     — GSM8K test split, 1319 problems. Score: \\boxed{N} or last
                number in model output equals the gold answer.
    math-500  — Hendrycks MATH-500 test split. Score: \\boxed{N} equality
                with the gold answer.

For the full 10-benchmark suite (HumanEval / MBPP / MMLU / IFEval /
LiveCodeBench / AIME / GPQA — each needs its own scorer) use eval.sh.
"""

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

# Heavy imports (torch, transformers, datasets, peft) are deferred into
# load() / run_one_task() so `python evaluate.py --help` works in a fresh
# clone before users have run pip install.

# ─── Per-mode decoding defaults (mirror eval.sh) ────────────────────────────

MODE_DEFAULTS = {
    "ar":          dict(block_length=1,  threshold=None),
    "dlm":         dict(block_length=8,  threshold=0.9),
    "linear_spec": dict(block_length=32, threshold=0.0),
}


# ─── Inline scorers ─────────────────────────────────────────────────────────

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def _last_number(text: str) -> Optional[str]:
    """Pull the last number-like token from `text`. Strips commas."""
    cleaned = text.replace(",", "")
    matches = _NUMBER_RE.findall(cleaned)
    return matches[-1] if matches else None


def _boxed_answer(text: str) -> Optional[str]:
    """Return the last `\\boxed{...}` payload, or None."""
    matches = _BOXED_RE.findall(text)
    return matches[-1].strip() if matches else None


def _numbers_equal(a: str, b: str) -> bool:
    """Float-aware equality (so '18', '18.0', and '18.00' all match)."""
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return a.strip() == b.strip()


def score_gsm8k(model_out: str, gold: str) -> bool:
    pred = _boxed_answer(model_out) or _last_number(model_out)
    return pred is not None and _numbers_equal(pred, gold)


def score_math500(model_out: str, gold: str) -> bool:
    # MATH gold is the literal contents of \boxed{...} in the solution.
    pred = _boxed_answer(model_out)
    if pred is None:
        return False
    # Normalize whitespace + strip surrounding $$.
    norm = lambda s: re.sub(r"\s+", "", s.strip().strip("$"))
    return norm(pred) == norm(gold) or _numbers_equal(pred, gold)


# ─── Task registry ──────────────────────────────────────────────────────────

@dataclass
class Task:
    name: str
    hf_dataset: str         # `datasets.load_dataset` repo id
    hf_split: str           # which split to score
    question_field: str     # column with the problem statement
    gold_extractor: Callable[[dict], str]  # row -> gold answer string
    scorer: Callable[[str, str], bool]
    instruction: str        # appended in front of the question


TASKS = {
    "gsm8k": Task(
        name="gsm8k",
        hf_dataset="openai/gsm8k",
        hf_split="test",
        question_field="question",
        gold_extractor=lambda row: row["answer"].split("####")[-1].strip().replace(",", ""),
        scorer=score_gsm8k,
        instruction=(
            "Solve the following math problem. Put the final numerical answer "
            "inside \\boxed{} at the very end.\n\n"
        ),
    ),
    "math-500": Task(
        name="math-500",
        hf_dataset="HuggingFaceH4/MATH-500",
        hf_split="test",
        question_field="problem",
        gold_extractor=lambda row: row["answer"],
        scorer=score_math500,
        instruction=(
            "Solve the following math problem. Put the final answer inside "
            "\\boxed{} at the very end.\n\n"
        ),
    ),
}


# ─── Generation dispatch ────────────────────────────────────────────────────

def _round_to_block(n: int, block: int) -> int:
    return max(block, (n // block) * block)


def left_pad(seqs, pad_id: int):
    """LEFT-pad a list of 1D token-id tensors to a common length.

    Real tokens are RIGHT-aligned so every sequence's generation position lands at
    the same right edge (block-diffusion appends on the right uniformly). Returns
    (ids [B, L], attn_mask [B, L]) with attn_mask 1=real, 0=pad. Pure/CPU-testable.
    """
    import torch
    lengths = [int(s.numel()) for s in seqs]
    L = max(lengths)
    B = len(seqs)
    ids = torch.full((B, L), int(pad_id), dtype=torch.long)
    mask = torch.zeros((B, L), dtype=torch.long)
    for i, s in enumerate(seqs):
        n = lengths[i]
        ids[i, L - n:] = s.to(torch.long).view(-1)
        mask[i, L - n:] = 1
    return ids, mask


def generate(model, tokenizer, prompt_ids, mode: str, max_new_tokens: int,
             block_length: int, threshold: Optional[float],
             max_thinking_tokens: int) -> tuple:
    """Dispatch to the right `model.X_generate` for the chosen mode.
    Returns (output_ids, nfe)."""
    eos = tokenizer.eos_token_id
    if mode == "ar":
        return model.ar_generate(
            prompt_ids=prompt_ids, max_new_tokens=max_new_tokens, eos_token_id=eos,
        )
    if mode == "dlm":
        n = _round_to_block(max_new_tokens, block_length)
        return model.generate(
            prompt_ids, max_new_tokens=n, block_length=block_length,
            threshold=threshold, eos_token_id=eos,
            max_thinking_tokens=max_thinking_tokens,
        )
    if mode == "linear_spec":
        n = _round_to_block(max_new_tokens, block_length)
        return model.linear_spec_generate(
            prompt_ids, max_new_tokens=n, block_length=block_length,
            eos_token_id=eos, max_thinking_tokens=max_thinking_tokens,
        )
    raise ValueError(f"unknown mode {mode!r}")


def _sparse_base_ratio(args) -> float:
    """Resolve the adaptive `base_ratio` for the sparse config.

    Precedence: explicit --base-ratio wins; otherwise under --dynamic a positive
    --keep-ratio is reused as the base (so `--dynamic --keep-ratio 0.3` is honored
    instead of silently falling back to 0.5); otherwise 0.5."""
    if args.base_ratio is not None:
        return args.base_ratio
    if args.dynamic and args.keep_ratio and args.keep_ratio > 0:
        return args.keep_ratio
    return 0.5


def run_one_task(model, tokenizer, task: Task, args) -> dict:
    from datasets import load_dataset

    print(f"\n── {task.name} ── loading {task.hf_dataset} [{task.hf_split}]", flush=True)
    if task.hf_dataset == "openai/gsm8k":
        ds = load_dataset(task.hf_dataset, "main", split=task.hf_split)
    else:
        ds = load_dataset(task.hf_dataset, split=task.hf_split)
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))

    correct = 0
    total = 0
    total_new_tokens = 0
    total_nfe = 0
    t0 = time.time()

    # ── Phase 2 batched path: --sparse --sparse-batch --batch-size N ──────────
    # Process N problems per forward via LEFT-padded, per-sequence column selection.
    if args.sparse and args.sparse_batch and args.batch_size > 1:
        import torch
        from sparse_port.config import SparseConfig
        from sparse_port.generate import sparse_generate
        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
        n_tok = _round_to_block(args.max_new_tokens, args.block_length)
        rows = list(ds)
        for start in range(0, len(rows), args.batch_size):
            chunk = rows[start:start + args.batch_size]
            golds = [task.gold_extractor(r) for r in chunk]
            seqs = []
            for r in chunk:
                messages = [{"role": "user", "content": task.instruction + r[task.question_field]}]
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                seqs.append(tokenizer(prompt, return_tensors="pt").input_ids[0])
            batch_ids, attn_mask = left_pad(seqs, pad_id)
            batch_ids = batch_ids.to(model.device)
            attn_mask = attn_mask.to(model.device)
            sp_cfg = SparseConfig(
                enabled=True, keep_ratio=args.keep_ratio, per_head=args.per_head,
                pool_kernel_size=args.pool_kernel_size, fixed_update=args.fixed_update,
                dynamic=args.dynamic, tau=args.tau,
                base_ratio=_sparse_base_ratio(args), batched=True,
                mlp_sparse=args.mlp_sparse, mlp_keep_ratio=args.mlp_keep_ratio,
                reactive_drift=args.reactive_drift,
            )
            out_ids, nfe = sparse_generate(
                model, batch_ids, sp_cfg, max_new_tokens=n_tok,
                block_length=args.block_length, threshold=args.threshold,
                eos_token_id=tokenizer.eos_token_id,
                max_thinking_tokens=args.max_thinking_tokens,
                attention_mask=attn_mask,
            )
            gen = out_ids[:, batch_ids.shape[1]:]
            eos_id = tokenizer.eos_token_id
            for j in range(len(chunk)):
                g = gen[j]
                # The batch runs until ALL rows hit EOS, so a row that finished early
                # keeps generating past its own EOS. Those trailing tokens would let
                # the last-number/last-boxed scorer read garbage, so truncate each row
                # at its FIRST EOS (matching the batch=1 trimmed output) before scoring.
                if eos_id is not None:
                    hit = (g == eos_id).nonzero(as_tuple=False)
                    if hit.numel():
                        g = g[: int(hit[0, 0])]
                new_text = tokenizer.decode(g, skip_special_tokens=True)
                ok = task.scorer(new_text, str(golds[j]))
                correct += int(ok)
                total += 1
                total_new_tokens += int(g.numel())
            # One forward serves the whole batch: count NFE once per batch so avg_nfe
            # (per-problem) and TPF reflect the batched throughput.
            total_nfe += int(nfe) if isinstance(nfe, (int, float)) else 0
            if total % args.print_every < args.batch_size:
                acc = 100.0 * correct / total
                elapsed = time.time() - t0
                print(f"  [{total:5d}/{len(rows)}]  acc={acc:5.2f}%  "
                      f"avg_tok={total_new_tokens/total:6.1f}  "
                      f"per-problem={elapsed/total:5.2f}s  ({elapsed:.0f}s)", flush=True)
        acc = 100.0 * correct / max(total, 1)
        avg_tok = total_new_tokens / max(total, 1)
        avg_nfe = total_nfe / max(total, 1)
        tpf = total_new_tokens / max(total_nfe, 1)
        elapsed = time.time() - t0
        print(f"  ✓ {task.name:<12} acc={acc:5.2f}%  avg_tok={avg_tok:6.1f}  "
              f"avg_nfe={avg_nfe:6.1f}  TPF={tpf:5.2f}  per-problem={elapsed/max(total,1):.2f}s  "
              f"({total} problems, batch={args.batch_size})", flush=True)
        return dict(task=task.name, num_entries=total, accuracy=acc,
                    avg_tokens=avg_tok, avg_nfe=avg_nfe, tpf=tpf,
                    elapsed_seconds=elapsed)

    for i, row in enumerate(ds):
        question = row[task.question_field]
        gold = task.gold_extractor(row)

        messages = [{"role": "user", "content": task.instruction + question}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

        if args.sparse:
            # Lazy import so non-sparse runs are unaffected.
            from sparse_port.config import SparseConfig
            from sparse_port.generate import sparse_generate
            sp_cfg = SparseConfig(
                enabled=True,
                keep_ratio=args.keep_ratio,
                per_head=args.per_head,
                pool_kernel_size=args.pool_kernel_size,
                fixed_update=args.fixed_update,
                dynamic=args.dynamic,
                tau=args.tau,
                base_ratio=_sparse_base_ratio(args),
                batched=args.sparse_batch,
                mlp_sparse=args.mlp_sparse, mlp_keep_ratio=args.mlp_keep_ratio,
                reactive_drift=args.reactive_drift,
            )
            n = _round_to_block(args.max_new_tokens, args.block_length)
            out_ids, nfe = sparse_generate(
                model, prompt_ids, sp_cfg,
                max_new_tokens=n, block_length=args.block_length,
                threshold=args.threshold, eos_token_id=tokenizer.eos_token_id,
                max_thinking_tokens=args.max_thinking_tokens,
            )
        else:
            out_ids, nfe = generate(
                model, tokenizer, prompt_ids,
                mode=args.mode, max_new_tokens=args.max_new_tokens,
                block_length=args.block_length, threshold=args.threshold,
                max_thinking_tokens=args.max_thinking_tokens,
            )
        new_ids = out_ids[0, prompt_ids.shape[1]:]
        new_text = tokenizer.decode(new_ids, skip_special_tokens=True)

        ok = task.scorer(new_text, str(gold))
        correct += int(ok)
        total += 1
        total_new_tokens += int(new_ids.numel())
        total_nfe += int(nfe) if isinstance(nfe, (int, float)) else 0

        if (i + 1) % args.print_every == 0:
            acc = 100.0 * correct / total
            tpf = total_new_tokens / max(total_nfe, 1)
            elapsed = time.time() - t0
            print(f"  [{i+1:5d}/{len(ds)}]  acc={acc:5.2f}%  "
                  f"avg_tok={total_new_tokens/total:6.1f}  "
                  f"avg_nfe={total_nfe/total:6.1f}  "
                  f"TPF={tpf:5.2f}  ({elapsed:.0f}s)", flush=True)

    acc = 100.0 * correct / max(total, 1)
    avg_tok = total_new_tokens / max(total, 1)
    avg_nfe = total_nfe / max(total, 1)
    tpf = total_new_tokens / max(total_nfe, 1)
    print(f"  ✓ {task.name:<12} acc={acc:5.2f}%  avg_tok={avg_tok:6.1f}  "
          f"avg_nfe={avg_nfe:6.1f}  TPF={tpf:5.2f}  ({total} problems)", flush=True)
    return dict(task=task.name, num_entries=total, accuracy=acc,
                avg_tokens=avg_tok, avg_nfe=avg_nfe, tpf=tpf,
                elapsed_seconds=time.time() - t0)


# ─── Model load ─────────────────────────────────────────────────────────────

def load(args) -> tuple:
    import torch
    from transformers import AutoModel, AutoTokenizer
    print(f"Loading {args.model} ...", file=sys.stderr, flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    if getattr(args, "device_map", None):
        # shard across visible GPUs (for models > one GPU's VRAM, e.g. 14B).
        # No .to(): accelerate places shards; io_same_device returns output on cuda:0.
        m = AutoModel.from_pretrained(args.model, trust_remote_code=True,
                                      torch_dtype=dtype, device_map=args.device_map)
    else:
        m = AutoModel.from_pretrained(args.model, trust_remote_code=True, torch_dtype=dtype).to(args.device)

    if args.lora or args.lora_path:
        from peft import PeftModel
        lora_dir = args.lora_path or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "miscs", "linear_spec_lora")
        if not os.path.isfile(os.path.join(lora_dir, "adapter_config.json")):
            sys.exit(f"ERROR: LoRA adapter_config.json not found at {lora_dir}. "
                     f"Run `bash scripts/fetch_bundled_lora.sh` first.")
        print(f"Attaching LoRA from {lora_dir}", file=sys.stderr, flush=True)
        wrapped = PeftModel.from_pretrained(m, lora_dir).eval()
        m = wrapped.model  # unwrap so .linear_spec_generate is reachable

    if args.mode != "linear_spec" and (args.lora or args.lora_path):
        print(f"WARNING: --lora ignored — only meaningful for --mode linear_spec",
              file=sys.stderr)

    m.eval()
    return m, tok


# ─── CLI ────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="nvidia/Nemotron-Labs-Diffusion-8B",
                   help="HuggingFace model id (default: %(default)s)")
    p.add_argument("--device-map", default=None,
                   help="accelerate device_map (e.g. 'auto') to shard across GPUs; "
                        "required for models > one GPU's VRAM (14B). Omit for single-device.")
    p.add_argument("--mode", default="dlm", choices=list(MODE_DEFAULTS.keys()),
                   help="Decoding path: ar | dlm | linear_spec")
    p.add_argument("--tasks", default="gsm8k",
                   help=f"Comma-separated task names. Available: {','.join(TASKS.keys())}")
    p.add_argument("--lora", action="store_true",
                   help="(linear_spec only) attach the bundled miscs/linear_spec_lora/ as the draft")
    p.add_argument("--lora-path", default=None,
                   help="Local directory containing adapter_config.json + adapter_model.safetensors")
    p.add_argument("--limit", type=int, default=None, help="Cap problems per task (smoke testing)")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--block-length", type=int, default=None,
                   help="Override per-mode default block_length")
    p.add_argument("--threshold", type=float, default=None,
                   help="Override per-mode default confidence threshold (dlm/linear_spec)")
    p.add_argument("--max-thinking-tokens", type=int, default=6000)
    # ── Column-sparse attention (sparse_port) ──────────────────────────────
    p.add_argument("--sparse", action="store_true",
                   help="Route generation through the column-sparse decoder (sparse_port)")
    p.add_argument("--keep-ratio", type=float, default=0.5,
                   help="Fraction of prefix key positions kept (-1 => adaptive). Under "
                        "--dynamic a positive value also seeds the adaptive base_ratio "
                        "(unless --base-ratio is given). Sparse only.")
    p.add_argument("--base-ratio", type=float, default=None,
                   help="Base ratio for the --dynamic adaptive formula. Overrides the "
                        "value derived from --keep-ratio; defaults to 0.5. Sparse only.")
    p.add_argument("--tau", type=float, default=0.9,
                   help="Drift threshold for dynamic adaptive sparsity. Sparse only.")
    p.add_argument("--fixed-update", type=int, default=8,
                   help="Rebuild dense+sparse cache every N denoise steps (0 => block start only). Sparse only.")
    p.add_argument("--dynamic", action="store_true",
                   help="Enable adaptive-ratio drift gating. Sparse only.")
    p.add_argument("--sparse-batch", action="store_true",
                   help="Phase 2: per-sequence batched selection (batch>1). Sparse only.")
    p.add_argument("--batch-size", type=int, default=1,
                   help="Problems per forward for the batched sparse path "
                        "(needs --sparse --sparse-batch; >1 enables LEFT-padded batching). "
                        "Sparse only.")
    p.add_argument("--per-head", action="store_true", default=True,
                   help="Per-KV-head importance (default on). Sparse only.")
    p.add_argument("--no-per-head", dest="per_head", action="store_false",
                   help="Disable per-head importance (use shared). Sparse only.")
    p.add_argument("--pool-kernel-size", type=int, default=3,
                   help="Max-pool importance kernel over seq (odd; 1 disables). Sparse only.")
    p.add_argument("--mlp-sparse", action="store_true",
                   help="Enable delta-cache MLP column-sparsity (shares attention's "
                        "cache_state/drift schedule). Sparse only.")
    p.add_argument("--mlp-keep-ratio", type=float, default=0.5,
                   help="Fraction of SwiGLU intermediate neurons kept on SPARSE steps "
                        "(1.0 == exact dense). Needs --mlp-sparse. Sparse only.")
    p.add_argument("--reactive-drift", action="store_true",
                   help="Use Sparse-dLLM same-step reactive drift gating (drift measured "
                        "and dense refresh the SAME step) instead of the default deferred "
                        "(next-step) refresh. Needs --dynamic. Sparse only.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--print-every", type=int, default=50, help="Progress every N problems")
    p.add_argument("--output", default=None,
                   help="If set, write per-task results to this JSON file")
    args = p.parse_args()

    defaults = MODE_DEFAULTS[args.mode]
    if args.block_length is None:
        args.block_length = defaults["block_length"]
    if args.threshold is None:
        args.threshold = defaults["threshold"]

    task_names = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = set(task_names) - TASKS.keys()
    if unknown:
        sys.exit(f"ERROR: unknown task(s) {sorted(unknown)}. "
                 f"Available: {sorted(TASKS.keys())}. For the full 10-benchmark "
                 f"suite, use eval.sh.")

    m, tok = load(args)
    results = [run_one_task(m, tok, TASKS[name], args) for name in task_names]

    # Summary
    print("\n── summary ──")
    print(f"  mode={args.mode}  lora={'on' if (args.lora or args.lora_path) else 'off'}  "
          f"model={args.model}")
    print(f"  {'task':<14} {'acc%':>7} {'avg_tok':>8} {'avg_nfe':>8} {'TPF':>6}")
    for r in results:
        print(f"  {r['task']:<14} {r['accuracy']:>7.2f} {r['avg_tokens']:>8.1f} "
              f"{r['avg_nfe']:>8.1f} {r['tpf']:>6.2f}")
    if args.output:
        with open(args.output, "w") as f:
            json.dump({"args": vars(args), "results": results}, f, indent=2)
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
