from dataclasses import dataclass


@dataclass
class SparseConfig:
    """All knobs for column-sparsity attention. keep_ratio == -1.0 enables adaptive ratio."""
    enabled: bool = True
    keep_ratio: float = 0.5          # fraction of prefix key positions kept; -1.0 => adaptive
    per_head: bool = True            # per-KV-head importance vs single shared
    pool_kernel_size: int = 3        # max-pool importance over seq (odd; 1 disables)
    fixed_update: int = 8            # static: rebuild dense+sparse every N denoise steps (0 => only at block start)
    dynamic: bool = False            # enable adaptive-ratio drift gating
    tau: float = 0.9                 # drift threshold (dynamic only)
    dynamic_scheme: str = "h_verify" # "h_verify" (last-token hidden) | "v_verify" (last-token value)
    base_ratio: float = 0.5          # base for adaptive formula when keep_ratio == -1
    batched: bool = False            # Phase 2: per-sequence selection (batch>1)
    mlp_sparse: bool = False         # enable delta-cache MLP (SwiGLU) column-sparsity
    mlp_keep_ratio: float = 0.5      # fraction of SwiGLU intermediate neurons kept (delta path)
    reactive_drift: bool = False     # when True and dynamic, use Sparse-dLLM same-step
                                     # reactive drift gating (drift measured + dense refresh
                                     # the SAME step); default False = deferred (refresh the
                                     # NEXT step). Identical adaptive formula in both modes.

    @property
    def adaptive(self) -> bool:
        return self.keep_ratio == -1.0 or self.dynamic
