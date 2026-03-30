# Linear Attention Lazy Recurrent Scaling

- Date: 2026-03-30 17:50
- Branch / Worktree: `auto-research-20260330-173754`
- Commit: `3fa90cf` + working tree
- Objective: Remove the per-token full-state decay pass in `linear_attention`
- Primary metric: `prefill_tok_s_avg`
- Stop condition: `3` experiment rounds or `90` minutes

## Previous Reports Reviewed

1. `docs/research/2026-03-30-17-34-linear-inplace-block.md` - removing projection copy-out in linear attention regressed badly
2. `docs/research/2026-03-30-17-26-mlp-direct-buffer-downproj.md` - direct-buffer Metal `down_proj` regressed materially
3. `docs/research/2026-03-30-17-21-mlp-silu-mul-fuse.md` - fused backend `silu_mul` regressed badly
4. `docs/research/2026-03-30-17-08-gemm-heuristic-m512.md` - widening the 512-token Metal `gemm_nt` heuristic produced the current best win
5. `docs/research/2026-03-30-16-58-linear-rmsnorm-fuse.md` - helper-level linear-attention fusion gave only a small gain

## Goal

Reduce prefill time in `linear_attention` by removing the repeated `scale_f32` pass over each head's recurrent state matrix on every token.

## Hypothesis

The recurrent-state decay is currently applied eagerly with a full `key_head_dim * value_head_dim` scale pass before every readout and rank-1 update. Replacing that with a per-head lazy scale factor should preserve the math while converting the decay cost from matrix-sized bandwidth to vector-sized post-readout scaling.

## What We Tried

- Added `recurrent_scale` to `qw35_linear_cache_t`
- Initialized and freed the new per-head scale buffer in `qw35_linear_cache_init()` / `qw35_linear_cache_free()`
- Reworked `linear_attention.c` so each head carries a lazy logical scale instead of eagerly scaling the full recurrent matrix
- Added a low-scale fallback that materializes the decayed state in place when the cached scale drops below `1e-4`
- Reused the existing `scale_f32` backend op to scale the smaller `kv_mem`, `delta`, and `core` vectors

## What Worked

- Targeted linear-attention and backend batch correctness tests passed
- The code change stayed local to the linear-attention cache representation and update path

## What Did Not Work

- The real benchmark regressed badly on both runs
- The regression was large enough that noise does not change the decision:
  first run `62.752038 tok/s`, rerun `65.281939 tok/s`
- The run-to-run variance was also worse than the current best baseline, which suggests this representation interacts poorly with the real workload even though the math stays correct

## Benchmark Setup

```bash
python3 tools/benchmark_standard.py run --build-mode release --scenario real-2b-pp512-mixed-metal-accelerate --output-dir /tmp/qw35-auto-round7-linear-lazy-scale
python3 tools/benchmark_standard.py compare --baseline /tmp/qw35-auto-round3-gemm-heuristic/20260330T085711.741810+0000.json --current /tmp/qw35-auto-round7-linear-lazy-scale/20260330T094718.518371+0000.json
```

- Baseline artifact / run: `/tmp/qw35-auto-round3-gemm-heuristic/20260330T085711.741810+0000.json`
- Current artifact / run: `/tmp/qw35-auto-round7-linear-lazy-scale/20260330T094718.518371+0000.json`
- Environment notes: Apple Silicon Mac, release build, shared `.cache` symlinked into the isolated worktree, rerun confirmation at `/tmp/qw35-auto-round7-linear-lazy-scale-rerun/20260330T095003.192795+0000.json`

## Benchmark Result

| Metric | Baseline | Current | Delta | Better? |
| --- | ---: | ---: | ---: | --- |
| `prefill_tok_s_avg` | 110.624925 | 62.752038 | -43.27% | no |

## Decision

- Keep code: no
- Reason: Two real benchmark runs both landed far below the current best baseline, so this lazy-scaling formulation is not a viable optimization

## Next Idea

Revert this experiment and do one more profile-guided pass on the surviving winner to find the next dominant bucket, with emphasis on operations still left on the CPU side of prefill rather than more copy-removal experiments.
