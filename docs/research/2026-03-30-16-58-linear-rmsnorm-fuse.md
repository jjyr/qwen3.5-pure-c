# Linear Attention Gated RMSNorm Fusion

- Date: 2026-03-30 16:58
- Branch / Worktree: `auto-research-20260330-163518`
- Commit: `c2fd4a0` + working tree
- Objective: Reduce prefill CPU work inside `linear_attention`
- Primary metric: `prefill_tok_s_avg`

## Previous Reports Reviewed

1. `docs/research/2026-03-30-16-43-silu-vforce.md`
2. `none`
3. `none`
4. `none`
5. `none`

## Goal

Reduce repeated memory passes in `qw35_rmsnorm_gated_inplace()` after the round 1 `silu` win.

## Hypothesis

`linear_attention` still spends too much time in a helper that:

- computes RMS variance with a scalar loop
- scales `x` in a dedicated pass
- computes `silu(gate)` in a temporary buffer
- multiplies `x * gate`
- multiplies again by `weight`

Using `backend->ops.dot_f32` for the norm and folding the final scaling and multiply work into a single writeback loop should cut CPU bandwidth pressure enough to show up in the real prefill benchmark.

## What We Tried

- Reworked `qw35_rmsnorm_gated_inplace()` in `linear_attention.c`
- Switched variance accumulation to `backend->ops.dot_f32` when available
- Removed the standalone `scale_f32` pass
- Replaced the two post-`silu` multiply passes with one fused loop:
  `x[i] = x[i] * inv_rms * weight[i] * silu(gate[i])`

## What Worked

- Targeted tests stayed green
- The real prefill benchmark improved on top of the round 1 winner
- The change stayed local to one helper and did not add new backend plumbing

## What Did Not Work

- The gain was real but small, which confirms this helper is not the dominant remaining bottleneck
- Profile data still showed `gemm_nt` as the largest backend bucket

## Verification

```bash
make build/test_backend_parity build/test_linear_attention_prefill build/test_linear_attention_decode build/test_linear_attention_large_value_dim
./build/test_backend_parity
./build/test_linear_attention_prefill
./build/test_linear_attention_decode
./build/test_linear_attention_large_value_dim
```

## Benchmark Setup

```bash
python3 tools/benchmark_standard.py run --scenario real-2b-pp512-mixed-metal-accelerate --output-dir /tmp/qw35-auto-round2-fused-rmsnorm
python3 tools/benchmark_standard.py compare --baseline /tmp/qw35-auto-round1-silu/20260330T084049.930204+0000.json --current /tmp/qw35-auto-round2-fused-rmsnorm/20260330T085048.419492+0000.json
```

- Baseline artifact / run: `/tmp/qw35-auto-round1-silu/20260330T084049.930204+0000.json`
- Current artifact / run: `/tmp/qw35-auto-round2-fused-rmsnorm/20260330T085048.419492+0000.json`

## Benchmark Result

| Metric | Baseline | Current | Delta | Better? |
| --- | ---: | ---: | ---: | --- |
| `prefill_tok_s_avg` | 92.958019 | 95.669157 | +2.92% | yes |

## Decision

- Keep code: yes
- Reason: Small but measurable win on the real scenario, with minimal code risk

## Next Idea

Stop tuning helper-level CPU loops and revisit the default Metal `gemm_nt` heuristic with real-shape microbenchmarks. The profile says the remaining budget is in bigger matrix ops, not in this helper.
