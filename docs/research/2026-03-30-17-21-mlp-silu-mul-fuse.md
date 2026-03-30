# MLP Fused Silu-Mul Backend Op

- Date: 2026-03-30 17:21
- Branch / Worktree: `auto-research-20260330-170833`
- Commit: `ef3136d` + working tree
- Objective: Reduce MLP post-projection CPU work in prefill
- Primary metric: `prefill_tok_s_avg`
- Stop condition: `3` experiment rounds or `90` minutes

## Previous Reports Reviewed

1. `docs/research/2026-03-30-17-08-gemm-heuristic-m512.md`
2. `docs/research/2026-03-30-16-58-linear-rmsnorm-fuse.md`
3. `docs/research/2026-03-30-16-43-silu-vforce.md`
4. `none`
5. `none`

## Goal

Shrink the MLP CPU post-processing cost by fusing `silu(gate) * up` into one backend vector path instead of two passes.

## Hypothesis

The MLP batch path applies `silu` over a very large `count * hidden_dim` buffer and then does a second multiply pass with `up_buf`. A backend-level fused op should save one full buffer traversal and improve prefill throughput.

## What We Tried

- Added a new backend vtable op: `silu_mul_f32`
- Implemented it in the ref backend and in the Accelerate backend with chunked `vvexpf`
- Switched both `qw35_mlp_forward_ex()` and `qw35_mlp_forward_batch_ex()` to the fused op
- Extended backend parity to cover fused out-of-place and in-place behavior

## What Worked

- Targeted correctness tests passed
- The change stayed local to backend/MLP code and did not require new Metal kernels

## What Did Not Work

- The real benchmark regressed badly
- Fusing `silu` and `mul` in this form was substantially slower than the existing separate Accelerate paths
- The result suggests `vvexpf + scalar multiply` is not competitive here against the existing split implementation plus `vDSP_vmul`

## Verification

```bash
make MODE=release build/test_backend_parity build/test_mlp build/test_backend_batch_ops build/test_full_attention build/test_linear_attention_prefill
./build/test_backend_parity
./build/test_mlp
./build/test_backend_batch_ops
./build/test_full_attention
./build/test_linear_attention_prefill
```

## Benchmark Setup

```bash
python3 tools/benchmark_standard.py run --scenario real-2b-pp512-mixed-metal-accelerate --output-dir /tmp/qw35-auto-round4-mlp-silu-mul
python3 tools/benchmark_standard.py compare --baseline /tmp/qw35-auto-round3-gemm-heuristic/20260330T085711.741810+0000.json --current /tmp/qw35-auto-round4-mlp-silu-mul/20260330T092127.813921+0000.json
```

- Baseline artifact / run: `/tmp/qw35-auto-round3-gemm-heuristic/20260330T085711.741810+0000.json`
- Current artifact / run: `/tmp/qw35-auto-round4-mlp-silu-mul/20260330T092127.813921+0000.json`

## Benchmark Result

| Metric | Baseline | Current | Delta | Better? |
| --- | ---: | ---: | ---: | --- |
| `prefill_tok_s_avg` | 110.624925 | 56.797051 | -48.66% | no |

## Decision

- Keep code: no
- Reason: Large regression on the primary benchmark, despite passing correctness tests

## Next Idea

Keep the existing split Accelerate post-op path, and instead optimize Metal MLP batching around it:
drive the `down_proj` GEMM directly from the already-populated Metal shared buffer instead of routing through the generic `gemm_f32_nt` staging path.
