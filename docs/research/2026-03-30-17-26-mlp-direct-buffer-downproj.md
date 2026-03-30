# MLP Direct-Buffer Metal Down Projection

- Date: 2026-03-30 17:26
- Branch / Worktree: `auto-research-20260330-172303`
- Commit: `ef3136d` + working tree
- Objective: Remove one generic staging hop from Metal MLP prefill batching
- Primary metric: `prefill_tok_s_avg`
- Stop condition: `3` experiment rounds or `90` minutes

## Previous Reports Reviewed

1. `docs/research/2026-03-30-17-21-mlp-silu-mul-fuse.md`
2. `docs/research/2026-03-30-17-08-gemm-heuristic-m512.md`
3. `docs/research/2026-03-30-16-58-linear-rmsnorm-fuse.md`
4. `docs/research/2026-03-30-16-43-silu-vforce.md`
5. `none`

## Goal

Trim MLP Metal prefill overhead without changing the math path by letting `down_proj` read directly from the already-populated shared `gate_buffer`.

## Hypothesis

`qw35_backend_metal_mlp_prefill_batch()` currently computes gate/up projections into shared Metal buffers, applies CPU-side post-processing on those same buffers, and then calls the generic `gemm_f32_nt` path for `down_proj`. That generic path copies the activation back into a staging input buffer even though the activation already lives in a Metal shared buffer. Encoding `down_proj` directly from `scope->gate_buffer` should avoid one staging hop and improve end-to-end prefill throughput.

## What We Tried

- Kept the existing MLP CPU post-op path unchanged
- Added a direct `down_proj` Metal matmul inside `qw35_backend_metal_mlp_prefill_batch()`
- Reused `scope->gate_buffer` as the left matrix and `scope->value_buffer` as the output buffer
- Fell back to the generic `gemm_f32_nt` path only if the direct matmul setup failed

## What Worked

- Targeted MLP correctness tests passed
- The implementation stayed localized to the Metal MLP batch helper

## What Did Not Work

- The real benchmark regressed materially
- Removing the explicit staging hop did not compensate for the changed execution path
- The result suggests the generic `gemm_f32_nt` path is doing something more favorable here than the naive direct-buffer encoding

## Verification

```bash
make MODE=release build/test_backend_batch_ops build/test_mlp build/qw35_bench
./build/test_backend_batch_ops
./build/test_mlp
```

## Benchmark Setup

```bash
python3 tools/benchmark_standard.py run --scenario real-2b-pp512-mixed-metal-accelerate --output-dir /tmp/qw35-auto-round5-mlp-direct-buffer
python3 tools/benchmark_standard.py compare --baseline /tmp/qw35-auto-round3-gemm-heuristic/20260330T085711.741810+0000.json --current /tmp/qw35-auto-round5-mlp-direct-buffer/20260330T092648.539589+0000.json
```

- Baseline artifact / run: `/tmp/qw35-auto-round3-gemm-heuristic/20260330T085711.741810+0000.json`
- Current artifact / run: `/tmp/qw35-auto-round5-mlp-direct-buffer/20260330T092648.539589+0000.json`

## Benchmark Result

| Metric | Baseline | Current | Delta | Better? |
| --- | ---: | ---: | ---: | --- |
| `prefill_tok_s_avg` | 110.624925 | 74.593876 | -32.57% | no |

## Decision

- Keep code: no
- Reason: Clear regression on the primary benchmark

## Next Idea

Pivot away from MLP batch internals for now. The next low-risk experiment is a true in-place Metal path for `linear_attention` prefill projections, mirroring the existing full-attention block approach and avoiding projection copy-out into arena buffers.
