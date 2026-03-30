# Linear Attention Two-Pass State Step

- Date: 2026-03-30 18:13
- Branch / Worktree: `auto-research-20260330-173754`
- Commit: `3fa90cf` + working tree
- Objective: Reduce recurrent-state memory traffic in `linear_attention`
- Primary metric: `prefill_tok_s_avg`
- Stop condition: `3` experiment rounds or `90` minutes

## Previous Reports Reviewed

1. `docs/research/2026-03-30-17-50-linear-lazy-scale.md` - lazy recurrent scaling regressed
2. `docs/research/2026-03-30-17-34-linear-inplace-block.md` - removing projection copy-out regressed
3. `docs/research/2026-03-30-17-26-mlp-direct-buffer-downproj.md` - direct-buffer MLP down projection regressed
4. `docs/research/2026-03-30-17-21-mlp-silu-mul-fuse.md` - fused backend `silu_mul` regressed
5. `docs/research/2026-03-30-17-08-gemm-heuristic-m512.md` - Metal heuristic widening remains the only large win

## Goal

Reduce linear-attention prefill cost without changing the math by collapsing four recurrent-state traversals into two.

## Hypothesis

The profile on the surviving winner shows `linear_attention` as the largest runtime bucket, with significant backend time in `scale`, `gemv_t`, and `ger`. The current recurrent step performs decay, readout, rank-1 update, and a second readout as separate passes over the same `128 x 128` state. Rewriting that step as:

- pass 1: decay in place + accumulate `kv_mem`
- pass 2: update state + accumulate `core`

should cut state-memory traffic substantially while preserving exact math.

## What We Tried

- Replaced the recurrent-state helper sequence in `linear_attention.c`
- Added a fused two-pass state step that computes the same `kv_mem`, `delta`, updated state, and `core`
- Verified the change with `test_backend_batch_ops`, `test_linear_attention_prefill`, `test_linear_attention_decode`, and `test_linear_attention_large_value_dim`
- Re-ran this experiment in isolation after the user noted that an external program had been running during earlier measurements

## What Worked

- Correctness tests passed
- The implementation stayed local to `linear_attention.c`
- The retry removed the “maybe the machine was busy” ambiguity

## What Did Not Work

- Even the isolated quiet rerun still regressed against the fresh clean baseline
- This confirms that fewer passes over the recurrent-state matrix do not translate into better end-to-end prefill here

## Benchmark Setup

```bash
python3 tools/benchmark_standard.py run --build-mode release --scenario real-2b-pp512-mixed-metal-accelerate --output-dir /tmp/qw35-auto-round8-retry
python3 tools/benchmark_standard.py compare --baseline /tmp/qw35-auto-local-baseline-late/20260330T100148.915346+0000.json --current /tmp/qw35-auto-round8-retry/20260330T101307.486035+0000.json
```

- Baseline artifact / run: `/tmp/qw35-auto-local-baseline-late/20260330T100148.915346+0000.json`
- Current artifact / run: `/tmp/qw35-auto-round8-retry/20260330T101307.486035+0000.json`
- Environment notes: isolated rerun after removing the background-program interference reported by the user

## Benchmark Result

| Metric | Baseline | Current | Delta | Better? |
| --- | ---: | ---: | ---: | --- |
| `prefill_tok_s_avg` | 78.661334 | 66.786487 | -15.10% | no |

## Decision

- Keep code: no
- Reason: The quiet rerun still lands well below the fresh clean baseline

## Next Idea

none
