# Linear Attention In-Place Metal Projection Block

- Date: 2026-03-30 17:34
- Branch / Worktree: `auto-research-20260330-173040`
- Commit: `ef3136d` + working tree
- Objective: Avoid linear-attention projection copy-out into arena buffers
- Primary metric: `prefill_tok_s_avg`
- Stop condition: `3` experiment rounds or `90` minutes

## Previous Reports Reviewed

1. `docs/research/2026-03-30-17-26-mlp-direct-buffer-downproj.md`
2. `docs/research/2026-03-30-17-21-mlp-silu-mul-fuse.md`
3. `docs/research/2026-03-30-17-08-gemm-heuristic-m512.md`
4. `docs/research/2026-03-30-16-58-linear-rmsnorm-fuse.md`
5. `docs/research/2026-03-30-16-43-silu-vforce.md`

## Goal

Reduce `linear_attention` prefill overhead by keeping projection outputs resident in the Metal prefill scope instead of copying them back into arena-owned buffers.

## Hypothesis

`full_attention` already has an in-place Metal block path that avoids a projection copy-out. `linear_attention` still copies `proj_qkvz` and `proj_ba` back into arena buffers before consuming them. Mirroring the full-attention pattern should cut copy-out and arena pressure enough to produce a small prefill win.

## What We Tried

- Added `qw35_backend_metal_linear_attention_prefill_block()`
- Refactored the existing Metal linear-attention projection code so the old API becomes a copy-out wrapper over an in-place helper
- Switched `linear_attention.c` batch prefill to use the in-place Metal block when available
- Kept the rest of the linear-attention computation unchanged

## What Worked

- Targeted linear-attention and backend batch tests passed
- The code stayed localized to linear-attention projection setup and Metal backend plumbing

## What Did Not Work

- The real benchmark regressed heavily
- Avoiding the projection copy-out was not enough to offset whatever scheduling or memory behavior changed under the new path
- This confirms the remaining wins are not in these projection copies

## Verification

```bash
make MODE=release build/test_backend_batch_ops build/test_linear_attention_prefill build/test_linear_attention_decode build/test_linear_attention_large_value_dim build/qw35_bench
./build/test_backend_batch_ops
./build/test_linear_attention_prefill
./build/test_linear_attention_decode
./build/test_linear_attention_large_value_dim
```

## Benchmark Setup

```bash
python3 tools/benchmark_standard.py run --scenario real-2b-pp512-mixed-metal-accelerate --output-dir /tmp/qw35-auto-round6-linear-block
python3 tools/benchmark_standard.py compare --baseline /tmp/qw35-auto-round3-gemm-heuristic/20260330T085711.741810+0000.json --current /tmp/qw35-auto-round6-linear-block/20260330T093421.479846+0000.json
```

- Baseline artifact / run: `/tmp/qw35-auto-round3-gemm-heuristic/20260330T085711.741810+0000.json`
- Current artifact / run: `/tmp/qw35-auto-round6-linear-block/20260330T093421.479846+0000.json`

## Benchmark Result

| Metric | Baseline | Current | Delta | Better? |
| --- | ---: | ---: | ---: | --- |
| `prefill_tok_s_avg` | 110.624925 | 76.459485 | -30.88% | no |

## Decision

- Keep code: no
- Reason: Clear regression on the primary benchmark

## Next Idea

The next credible direction is no longer “remove a copy.” It is either:

- a true GPU elementwise MLP block so Metal can keep all three MLP phases in one GPU-side pipeline, or
- a more structural linear-attention change such as implicit state scaling to remove the repeated full-state `scale_f32` passes.
