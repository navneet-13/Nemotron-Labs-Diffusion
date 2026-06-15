# Metrics Methodology — how FLOP reduction, keep ratio, and %SPARSE are measured

This documents *how* the sparse_port metrics are gathered, so the numbers are reproducible and their
limits are explicit. All instrumentation lives in `scripts/flop_analysis.py`. For the headline
results see `docs/SPARSE_PORT_IMPLEMENTATION.md` (§5) and `docs/batch_scaling_erosion.md`.

## Principle: measure what actually executed, never assume

The metrics are gathered by **wrapping the real attention and MLP forwards** and recording what each
call actually did, then delegating to the unchanged forward. Measurement is therefore **non-invasive**
(it cannot change the model's output) and reflects the **realized** computation, not a static
analytical model.

`install_instrumentation()` monkeypatches `sparse_attention_forward` and `sparse_mlp_forward` with
recording wrappers. Each wrapper:
1. lets the real forward run,
2. reads the **realized per-layer state** (`ctx.layer_cache_state[L]` in reactive mode, else the
   loop-scheduled `ctx.cache_state`) — i.e. whether this call actually ran FILTER (dense) or SPARSE,
3. accumulates counts/work into an `Accum`,
4. returns the real forward's output untouched.

> **Realized, not scheduled.** The single most important rule: read the state the layer *actually
> ran* (`layer_cache_state`), not the loop's *scheduled* cadence (`ctx.cache_state`). In reactive mode
> drift forces dense through `layer_cache_state`, bypassing `ctx.cache_state` — reading the schedule
> there silently undercounts dense work. (This was a real bug; see "Pitfalls".)

## The dense FLOP model (`per_layer_flops`)

A fixed, transparent matmul model of one transformer layer (2× MAC convention), at a given `kv_len`:

| term | formula | ~share @ kv≈300 | reduced by sparsity? |
|---|---|---|---|
| `mlp` (gate+up+down) | `2·q·H·I·3` | ~80% | yes — delta-cache |
| `qkv_proj` | `2·q·H·(q_dim+2·kv_dim)` | ~11% | **no** |
| `out_proj` | `2·q·q_dim·H` | ~8% | **no** |
| `attn_kv` (QKᵀ + A·V) | `4·N_q·q·kv·d` | ~1% | yes — column sparsity |

`total = mlp + qkv_proj + out_proj + attn_kv`. Only `mlp` and `attn_kv` shrink; the projections are
fixed overhead that dilutes the achievable saving.

## Realized ratios (the core measurements)

Two ratios, each averaged over **every denoise call** in the run (mixing FILTER calls at full cost
and SPARSE calls at reduced cost):

- **`attn_ratio = q_kv_sparse / q_kv_dense`.** Each denoise attention call adds `q_len·(prefix+q_len)`;
  a SPARSE call uses the kept-prefix length (`keep_num`), a FILTER call uses the full prefix (ratio 1).
- **`mlp_ratio = mlp_realized / mlp_dense`.** Each denoise MLP call adds `tokens·kept_neurons`: a
  FILTER call adds `tokens·I` (full intermediate), a SPARSE call adds `tokens·k` (kept neurons).

Both fold the FILTER/SPARSE step mix *and* the keep fraction into one number:
`mlp_ratio = %sparse + %sparse_complement·1 = %dense + %sparse·keep_frac`.

> **Ratio-of-sums, never mean-of-ratios.** Because `mean(aᵢ/bᵢ) ≠ (Σaᵢ)/(Σbᵢ)`, the ratios are
> formed by **summing the actual per-(step, layer) FLOPs first** (the `q_kv_*`, `mlp_*` accumulators
> add once per layer-call) and dividing the totals. This is the FLOP-weighted aggregate — the
> physically correct "fraction of total compute saved." An unweighted mean of per-step reduction
> ratios would be **wrong**: it over-weights cheap short-prefix steps. The combined-reduction weights
> use `avg_prefix` (a mean), but that is **exact, not an approximation** — `q_len` is constant per
> call, so `Σ kv = N·mean(kv)` and `per_layer_flops(mean_kv)` reproduces the true summed shares.
> The keep-fraction / kr_spread numbers *are* means, but they are diagnostics only (never inputs to
> the reduction); the decomposition `1 − mlp_ratio = %sparse·(1 − keep_frac)` is exact because
> tokens-per-call is constant.

## Keep ratio / keep_num (the per-sparse-step intensity)

Measured **directly from the live cache** on each realized SPARSE call (not inferred):
- **attention `keep_num`** = the stored sparse-prefix length (`sparse_cache.get(L)[0].shape[-2]`),
  averaged over SPARSE attention calls (`avg_attn_keep`). A raw token count.
- **MLP `keep_frac` = k/I** = kept-neuron count (`len(ctx.mlp_idx[L])`) over intermediate size,
  averaged over SPARSE MLP calls (`avg_mlp_keep_frac`). The effective MLP keep ratio.

These are read fresh from the current cache, so they are unaffected by any scheduling/lag subtlety.

## %SPARSE (realized sparse fraction)

`%SPARSE` = fraction of denoise attention calls (over **all layers**) that actually ran the sparse
path (`eff_cs == 2`). `%dense = 100 − %SPARSE`. Counted per-call from the realized state, so it
reflects reactive force-dense refreshes. (Counting at layer 0 only, or off the schedule, both give
wrong answers in reactive mode — see Pitfalls.)

## Combined FLOP reduction (the headline number)

```
saving% = 100 · ( F_attn_kv·(1 − attn_ratio) + F_mlp·(1 − mlp_ratio) ) / F_total
```
where `F_*` are the dense per-layer FLOP terms at the measured average prefix length. Only `attn_kv`
and `mlp` appear in the numerator; `qkv_proj + out_proj` sit in `F_total` and **dilute** the saving
(why combined < MLP-only reduction). This is a **per-forward** number — it assumes the same step count
as dense; it does not include any change in number of denoise steps.

## Two-driver decomposition

The MLP saving factors exactly into the two ways batching/large-blocks erode it:
```
1 − mlp_ratio = %sparse · (1 − keep_frac)
```
- `%sparse` ↓  →  **refresh driver** (`force.any()` forces more dense steps)
- `keep_frac` ↑ →  **keep-inflation driver** (`kr.max()` keeps more per sparse step)

Weighting the two across a sweep tells you which dominates.

## Divergence diagnostics (corroborating only)

Per-row drift signals, read **post-forward** (fresh) once per forward at layer 0:
- `force_dense_share` = fraction of drift-measured steps (`div_steps`) with ≥1 row voting dense.
  Denominator is `div_steps`, a *different* population from %SPARSE — it explains *why* %SPARSE moves
  but is **not** `1 − %SPARSE`.
- `kr_spread` = mean(`kr.max − kr.mean`) — the per-step over-serve gap from `kr.max()`.

## Validation

- **Parity:** `keep=1.0` is bit-identical to dense (`tests/test_attention_parity.py`) — confirms the
  sparse path is a faithful superset.
- **Dense baseline:** run `--keep-ratio 1.0 --fixed-update 1` (no `--dynamic`/`--mlp-sparse`) through
  the *same* harness for an exact-dense anchor (0% saving, %dense 100), so sparse numbers read as a
  delta against an identically-measured baseline.
- **Cross-check:** `mlp_ratio` reconstructed from `%sparse · keep_frac` must match the directly
  measured `mlp_ratio`; `denoise_calls / num_layers` must match `evaluate.py`'s `avg_nfe` (minus refresh).
- **Unit tests:** `tests/test_flop_erosion.py` pins the accumulators (divergence denominators, table
  rendering) — 65 CPU tests green.

## Pitfalls found and fixed (don't reintroduce)

1. **Scheduled vs realized `%SPARSE`** — counting off `ctx.cache_state` (the cadence) instead of
   realized `eff_cs` made `%SPARSE` blind to reactive refreshes (reported a flat ~75% when the real
   sparse fraction fell to ~23%). Fixed: read `layer_cache_state`, count per-call over all layers.
2. **One-step divergence lag** — reading `last_force_vec` *before* the forward stashed it lagged the
   vote histogram a step and dropped each block's highest-drift step. Fixed: read post-forward.
3. **Label vs data** — a measurement is "drift-only" when `fixed_update == 0` *or*
   `fixed_update ≥ block_length` (cadence can't fire inside the block); both give identical numbers.
   Don't read a different label as different data.

## Caveats (carry into any claim)

- **Matmul-only** — no softmax/norms/kernel/memory; it is **compute, not wall-clock** (the sparse path
  is ~1.9× slower than dense without a fused kernel).
- **Per-forward** — the combined saving assumes equal step counts to dense; the separate (small, noisy)
  effect that sparse runs slightly fewer denoise forwards is excluded.
- **Sample size** — structural metrics (%SPARSE, keep_frac, ratios) stabilize at ~32 problems; absolute
  NFE/accuracy need the 250-problem eval and still carry ~±1.5–2 pt noise.

## Reproduce

```bash
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 python scripts/erosion_mode_compare.py <reactive|deferred> <B> <fixed_update> <block_length>
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 python scripts/step_decomposition.py  <reactive|deferred|dense> <B> <fixed_update> <block_length>
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0 python scripts/flop_analysis.py --erosion-analysis --erosion-batches 1,2,4 --limit 32
```
