# Delta-Cache MLP Column-Sparsity — Results (Nemotron-Labs-Diffusion-8B)

Chipmunk-style delta-cache MLP column-sparsity on top of attention-adaptive prefix pruning.
At a FILTER (dense-refresh) step the full SwiGLU MLP runs and the top-`mlp_keep_ratio`
intermediate neurons (by `|act|·‖down_col‖`) are cached; at SPARSE steps only the kept
neurons are recomputed and `out = out_cached + down(act_sparse − stale_act)`, i.e. dropped
neurons keep their frozen filter-time contribution. The MLP shares attention's
drift-triggered dense-refresh schedule. At `mlp_keep_ratio=1.0` the delta path is
mathematically exact dense (verified token-for-token at fp32).

## Why this matters here
Nemotron's SwiGLU MLP is **flat** (`docs/mlp_skew.md`: ~85% of neurons hold 90% of output
mass), so naive neuron-dropping would be lossy. The delta cache sidesteps this: dropped
neurons are not zeroed, only frozen, so the error is just their *drift* since the last
refresh — which is small and is bounded by the adaptive refresh cadence.

## Accuracy — GSM8K, 200 problems
Common config: attention adaptive (`keep_ratio=-1, dynamic, tau=0.9`), block_length=8,
threshold=0.9, max_new_tokens=512, bf16, 1× RTX A5000.

| config | accuracy | avg_nfe | TPF |
|---|---|---|---|
| dense baseline | 91.50% | 145.4 | 1.63 |
| attention-only adaptive | 90.50% | 149.8 | 1.61 |
| + MLP delta **keep 1.0** (exact control) | 92.50% | 150.3 | 1.61 |
| + MLP delta **keep 0.7** | 89.50% | 150.4 | 1.61 |
| + MLP delta **keep 0.5** | **91.50%** | 146.6 | 1.54 |

**Verdict:** delta-cache MLP holds GSM8K accuracy **within n=200 sampling noise of dense**
despite the flat MLP — every config lands in the 90.5–92.5% band (dense 91.5, attn-only 90.5,
keep 1.0 → 92.5, keep 0.7 → 89.5, keep 0.5 → 91.5) with **no monotonic trend** in the keep
ratio. The keep-ratio sweep (0.5→91.5, 0.7→89.5, 1.0→92.5) moves non-monotonically within
~3 pts, so the takeaway is *not* that keep 0.5 is exactly lossless — keep 0.5 coincidentally
matching dense at 91.5% is one draw inside that noise band, not a reproducible equality. The
honest claim is: delta-cache MLP holds accuracy to within sampling noise on GSM8K. The
keep=1.0 control (92.50%) ≈ attention-only adaptive up to bf16 noise, confirming the
integration doesn't perturb the rest of the model. The non-monotonic 0.7 (89.50%) sits within
that same n=200 bf16/sampling noise (the runs differ by 1–3 pts across keep ratios with no
clear trend, consistent with borderline-problem chaos).

## FLOPs — measured (`docs/flop_analysis_mlp.md`, `scripts/flop_analysis.py --mlp-analysis`)
Per-layer FLOP shares at the measured avg context (kv_len≈162–205): MLP ≈ **80%**,
QKV+out-proj ≈ 19%, attention kv-dependent term ≈ 0.6–0.76%.

| config | realized MLP-matmul reduction | total-model FLOP reduction |
|---|---|---|
| attention-adaptive alone | — (attn-term cut 23%) | 0.14% |
| + MLP delta keep 0.5 | 26.3% | **~21.3%** |
| + MLP delta keep 0.7 | 16.0% | ~13.0% |

The realized MLP reduction (26%, not the nominal 50%) is diluted because only ~53% of
denoise MLP steps are SPARSE — the rest are full-dense FILTER refreshes driven by the shared
adaptive drift schedule. A less frequent refresh (higher tau / larger fixed_update) would
raise %SPARSE and the realized MLP saving, at some accuracy risk.

## Honest caveats
- **No wall-clock speedup on this hardware.** TPF at keep 0.5 is 1.54 vs 1.63 dense —
  slightly *slower*. The index-gather + sliced-weight matmul (`W[idx]`) is not kernel-
  efficient on GPU; the ~21% FLOP reduction is real but **needs a fused sparse-MLP kernel**
  to become latency (Sparse-dLLM ships custom CUDA for exactly this). The value delivered
  here is the validated mechanism + measured compute reduction, not speed.
- **Matmul-only FLOP count.** Excludes the cached-output add, the FILTER top-k/caching, and
  norm/rotary/softmax; counts gate/up/down + QK^T/AV/out-proj.
- **No weight-memory savings.** All gate/up/down weights stay resident; only the *computation*
  of dropped neurons is skipped on SPARSE steps.
- **Single benchmark.** GSM8K only. math-500 / the broader suite are not yet run — the
  "accuracy-neutral" claim is GSM8K-specific.
- **bf16 exactness.** keep=1.0 is exact only at fp32; in bf16 the delta reformulation rounds
  differently and can flip borderline problems (chaos, not a defect).

## Bottom line
Delta-cache MLP column-sparsity ports cleanly to Nemotron and **holds GSM8K accuracy to
within n=200 sampling noise of dense** (90.5–92.5% across keep ratios, no monotonic trend)
while cutting ~21% of total-model matmul FLOPs — ~150× the attention-only result at these
context lengths, and the first FLOP-significant win of the port. Turning that FLOP reduction
into latency requires a fused sparse-MLP kernel (future work).
