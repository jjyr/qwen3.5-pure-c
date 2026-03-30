# Linear Attention Conv1D Ring Buffer

- Date: 2026-03-30 18:35
- Branch / Worktree: `auto-research-20260330-173754`
- Commit: `3fa90cf` + working tree
- Objective: Reduce `linear_attention` conv1d overhead outside the backend buckets
- Primary metric: `prefill_tok_s_avg`
- Stop condition: `3` experiment rounds or `90` minutes

## Previous Reports Reviewed

1. `docs/research/2026-03-30-18-13-linear-fused-state-step.md` - recurrent-state two-pass fusion still regressed in a quiet rerun
2. `docs/research/2026-03-30-18-08-mlp-gpu-block.md` - GPU-side MLP block regressed heavily
3. `docs/research/2026-03-30-17-50-linear-lazy-scale.md` - lazy recurrent scaling regressed
4. `docs/research/2026-03-30-17-34-linear-inplace-block.md` - linear-attention in-place Metal projections regressed
5. `docs/research/2026-03-30-17-21-mlp-silu-mul-fuse.md` - backend-level fused MLP post-op regressed

## Goal

Target a part of `linear_attention` that does not appear in the backend buckets: the scalar `causal_conv1d` pre-processing over `6144` channels and kernel size `4`.

## Hypothesis

`causal_conv1d_apply_internal()` currently does a per-channel `memmove`, a small scalar kernel loop, and scalar `silu`. Replacing the shift buffer with a ring cursor and applying `silu` across a whole token through the backend should reduce the non-backend portion of `linear_attention` enough to show up in the real benchmark.

## What We Tried

- Added `conv_head` to `qw35_linear_cache_t`
- Reworked `causal_conv1d_apply_internal()` to use a shared ring cursor instead of per-channel `memmove`
- Added a `kernel_size == 4` unrolled fast path for the dot product inside the ring-buffer logic
- Applied `backend->ops.silu_f32()` token-wise when available instead of scalar `silu` inside the channel loop

## What Worked

- Linear-attention correctness tests passed
- The change targeted work that previous backend profiles did not expose directly

## What Did Not Work

- The real benchmark still regressed materially
- This combined ring-buffer plus vectorized-`silu` formulation is not a viable prefill optimization

## Benchmark Setup

```bash
python3 tools/benchmark_standard.py run --build-mode release --scenario real-2b-pp512-mixed-metal-accelerate --output-dir /tmp/qw35-auto-round10-conv-ring
python3 tools/benchmark_standard.py compare --baseline /tmp/qw35-auto-local-baseline-late/20260330T100148.915346+0000.json --current /tmp/qw35-auto-round10-conv-ring/20260330T103339.798578+0000.json
```

- Baseline artifact / run: `/tmp/qw35-auto-local-baseline-late/20260330T100148.915346+0000.json`
- Current artifact / run: `/tmp/qw35-auto-round10-conv-ring/20260330T103339.798578+0000.json`
- Environment notes: faster loop protocol without re-baselining the machine before every round

## Benchmark Result

| Metric | Baseline | Current | Delta | Better? |
| --- | ---: | ---: | ---: | --- |
| `prefill_tok_s_avg` | 78.661334 | 64.220567 | -18.36% | no |

## Decision

- Keep code: no
- Reason: The result regressed well beyond the benchmark threshold

## Next Idea

Keep investigating `causal_conv1d`, but isolate the cheaper part of the hypothesis: remove only the `memmove + kernel loop` overhead with a fixed-`kernel_size=4` hand-unrolled path, while leaving cache layout and scalar `silu` unchanged.
