# Attention column-sparsity: measured FLOP-reduction analysis

_Model: Nemotron-Labs-Diffusion-8B (hidden=4096, layers=34, n_q_heads=32, n_kv_heads=8, head_dim=128, intermediate=14336). GQA, SwiGLU MLP._

_Measured on 10 GSM8K problems, block_length=8, max_new_tokens=256, threshold=0.9._

## Formulas (2x multiply-add convention, per decoder layer)

For `q_len` query tokens attending to `kv_len` key positions:

```
QKV proj   : 2 * q_len * hidden * (n_q*d + 2*n_kv*d)      [q_len only]
QK^T       : 2 * n_q * q_len * kv_len * d                 [kv-dependent]
Attn.V     : 2 * n_q * q_len * kv_len * d                 [kv-dependent]
out proj   : 2 * q_len * (n_q*d) * hidden                 [q_len only]
MLP SwiGLU : 2 * q_len * hidden * intermediate * 3        [q_len only]
```
Column sparsity reduces ONLY the kv-dependent term (QK^T + Attn.V). Embedding / RMSNorm / rotary / softmax / lm-head are ignored (negligible or shared across configs).

## Part A -- per-layer FLOP split vs kv_len

| kv_len | attn-kv term | QKV+out proj | MLP |
|---:|---:|---:|---:|
| 64 | 0.24% | 19.18% | 80.58% |
| 256 | 0.95% | 19.05% | 80.00% |
| 512 | 1.89% | 18.87% | 79.25% |
| 1024 | 3.70% | 18.52% | 77.78% |
| 4096 | 13.33% | 16.67% | 70.00% |
| **205 (measured avg)** | **0.76%** | **19.08%** | **80.15%** |

At the measured avg kv_len (205), the kv-dependent attention term is only **0.76%** of a layer's FLOPs; the MLP dominates at **80.15%**. The attention term grows with kv_len but stays a minority until very long context.

## Part B -- measured realized reduction (3 configs)

`total-model-reduction = attn_kv_share * (1 - realized_ratio)`, with `attn_kv_share = 0.76%` at the measured avg kv_len, and `realized_ratio = sum(q*kv_sparse)/sum(q*kv_dense)` over denoise calls.

| config | attn-term reduction | total-model reduction | avg prefix len | %SPARSE steps | S/F/D steps |
|---|---:|---:|---:|---:|---:|
| dense | 0.00% | 0.00% | 196.7 | 0.0% | 0/0/966 |
| static-0.5 | 36.52% | 0.28% | 202.9 | 76.3% | 790/245/0 |
| adaptive | 22.17% | 0.17% | 205.1 | 52.1% | 551/506/0 |

`S/F/D` = SPARSE / FILTER / dense denoise steps. FILTER steps run full (dense) attention to rebuild the sparse prefix, so they dilute the realized savings. The `dense` config runs every denoise step dense (ratio 1.0, the parity baseline).

## Part C -- MLP headroom

At the measured avg kv_len, the MLP is **80.15%** of total per-layer FLOPs. This is the ceiling MLP column sparsity could address. A hypothetical MLP keep_ratio of **0.5** would cut `mlp_frac * (1 - keep_ratio)` = **40.08%** of total-model FLOPs -- far larger than what attention-only column sparsity delivers at these context lengths.

## Conclusion

At GSM8K context lengths (avg kv_len ~205), attention's kv-dependent term is a small slice (~0.76%) of model FLOPs and the MLP dominates (~80.15%). Even aggressive attention column sparsity therefore yields a small total-model FLOP reduction (best measured ~0.28%). MLP column sparsity at keep_ratio 0.5 would save ~40.08% of total FLOPs, motivating an MLP-sparsity port.
