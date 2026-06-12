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

## A/B Results (gsm8k-200, attn-adaptive τ=0.9 + adaptive-MLP, block 8, threshold 0.9)

| base_ratio | deferred (`reactive_drift=False`) | reactive (`reactive_drift=True`, Sparse-dLLM) | Δ |
|---|---|---|---|
| 0.5 | 91.00% | 91.50% | +0.5 |
| 0.7 | 89.50% | 90.50% | +1.0 |

**Finding:** the reactive same-step method is consistently better by +0.5–1.0 pt (same sign on
both base ratios), but the margin is within the n=200 sampling-noise band (~±1.5 pt) we measured
elsewhere. Directionally real and more principled (refresh at the step drift is detected, not one
step late) + faithful to Sparse-dLLM. NFE/TPF essentially unchanged between methods.

**Recommendation:** adopt reactive as the method (it's the faithful Sparse-dLLM design and never
worse here), but keep `reactive_drift=False` as the default-for-revert via the flag and tag
`drift-deferred-v1`. A larger-sample or multi-benchmark run would be needed to call the gain
statistically significant rather than directional.

Note: a real bug was found+fixed in reactive+mlp_sparse before these numbers — the post-block
dense refresh was running the MLP delta path on a stale per-layer cache_state (commit 789a025);
these results are post-fix.
