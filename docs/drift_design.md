# Drift-Gating Design: deferred (current) vs reactive (Sparse-dLLM)

Two implementations of the adaptive-ratio drift gating, selectable via
`SparseConfig.reactive_drift` (default `False` = deferred, the original port behavior).
The adaptive **formula** is identical in both; only WHEN the drift is measured and WHEN the
dense refresh happens differ.

## Revert point
Tag `drift-deferred-v1` (commit `7039e98`) is the deferred-only implementation, before the
reactive path was added. To revert entirely: `git checkout drift-deferred-v1` or set
`reactive_drift=False` (the default).

## Deferred (current default, `reactive_drift=False`)
- The drift metric (`h_verify`/`v_verify`) reference is captured at a FILTER step.
- The cosine sim + adaptive `keep_ratio` are computed in the **SPARSE branch** of
  `sparse_attention_forward`, and stashed in `ctx.last_keep_ratio[layer]`; `force_dense`
  is set for the **next** step.
- The generate loop's `cache_state` schedule is `fixed_update`-based; `force_dense` promotes
  the *next* step to a FILTER.
- So the ratio used at a FILTER comes from the **previous** SPARSE step's drift
  (deferred by one step). The MLP (after the MLP-fix) reads the same `last_keep_ratio[layer]`
  at the filter, so attention and MLP share one per-step ratio.

## Reactive (Sparse-dLLM method, `reactive_drift=True`)
Mirrors `sparse_modeling.py:929-1021` (`sparse_dynamic_ratio_forward`):
- At the **top of every** attention forward (when `cfg.dynamic`), compute the current drift
  metric, compare to the per-layer ref, compute `sim` and `current_keep_ratio` THIS step,
  and set `should_force_dense = sim < tau` (plus force-dense on the first step where the ref
  is initialized).
- If `should_force_dense`, this step is treated as a FILTER (`cache_state→1`) **same step**,
  rebuilding the sparse cache at `current_keep_ratio`, and the ref is updated to the current
  metric.
- The per-layer effective cache-state is stored so the **same-layer MLP** (which runs right
  after) uses the identical decision + ratio (`current_keep_ratio`), exactly as the
  Sparse-dLLM decoder feeds `current_keep_ratio` to `self.mlp(...)` (L1630-1644).

### Why it might help accuracy
The refresh happens at the step the drift is actually detected, using the ratio computed from
*that* step's drift (not one step stale), so the cache is never one step behind the content it
approximates — potentially fewer stale-cache errors at block/content transitions.

## Comparison plan
Run gsm8k-200, attention-adaptive (tau 0.9) + adaptive-MLP, with `reactive_drift` False vs
True; compare accuracy (and %SPARSE / realized FLOP). Keep whichever wins as the default;
the flag preserves the other.
