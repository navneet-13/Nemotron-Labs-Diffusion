# Batch-Scaling FLOP-Erosion — Measured

Config: adaptive attention (tau=0.9, base_ratio=0.5) + reactive drift + adaptive delta-cache MLP, batched per-sequence column selection. Random gsm8k prompts, left-padded. Only batch size varies.

| batch | %SPARSE | attn FLOP ratio | MLP FLOP ratio | total reduction % | avg attn keep_num | avg MLP keep frac | avg kr spread | force-dense share (of drift steps) | force-vote hist |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 46.8 | 0.821 | 0.810 | 15.4 | 122.6 | 0.593 | 0.0000 | 12.4% (n=2524) | {0: 2211, 1: 313} |
| 2 | 32.7 | 0.953 | 0.936 | 5.2 | 221.7 | 0.804 | 0.1117 | 32.3% (n=2111) | {0: 1429, 1: 629, 2: 53} |
| 4 | 22.6 | 0.981 | 0.974 | 2.1 | 277.3 | 0.886 | 0.2119 | 47.9% (n=1478) | {0: 770, 1: 414, 2: 147, 4: 13, 3: 134} |

**%SPARSE** = fraction of denoise attention calls that REALLY ran the sparse path (realized eff_cs==2, all layers), so it falls as reactive force-dense refreshes rise. The MLP saving factors exactly as `(%SPARSE/100) * (1 - keep_frac)`, separating the two erosion drivers:

- **Driver A, refresh** (`force.any()`): `%SPARSE` falls with batch -- more steps are forced fully dense. The count of sparse steps shrinks.
- **Driver B, keep-inflation** (`kr.max()`): **avg MLP keep frac** / **avg attn keep_num** rise -- the steps that DO stay sparse keep more columns/neurons. **avg kr spread** = mean(kr.max - kr.mean) is the per-step over-serve gap driving this.

Both are material; decompose the MLP-ratio change across batches to weight them (here ~2/3 keep-inflation, ~1/3 refresh).

**force-dense share** = fraction of the `n` drift-MEASURED steps (div_steps) in which >=1 row voted dense -- a per-row *intent* signal that EXPLAINS why %SPARSE falls (in reactive mode `force.any()` flips the whole step dense same-step). Its denominator (div_steps) differs from %SPARSE's (all denoise calls), so it is a corroborating diagnostic, not arithmetically `1 - %SPARSE`.
