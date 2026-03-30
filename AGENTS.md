# Project

## Purpose

This project is a pure C runtime for Qwen3.5-style text inference on Apple Silicon.

## Layout

The project uses a simple top-level layout. Production `.c` and `.h` files live in the repository root instead of nested source directories.

## Test Commands

```bash
make test
```

## Development

* Do not test Makefile, config file changes.
* When start an optimization, use benchmark to ensure it is working.

## Benchmark

Use the Python benchmark standards runner for long-term performance tracking.

- Fixed benchmark scenarios live in `benchmarks/scenarios.json`
- Run artifacts are persisted under `.cache/qw35/benchmarks/runs`
- Promoted baselines are stored under `.cache/qw35/benchmarks/baselines`

Primary commands:

```bash
make bench-standard-list
make MODE=release bench-standard
python3 tools/benchmark_standard.py run --scenario tiny-ref-pp16 --output-dir /tmp/qw35-benchmark-runs
python3 tools/benchmark_standard.py baseline --run .cache/qw35/benchmarks/runs/<timestamp>.json --name local-release
python3 tools/benchmark_standard.py compare --baseline .cache/qw35/benchmarks/baselines/local-release.json --current .cache/qw35/benchmarks/runs/<timestamp>.json
```

Notes:

- `make bench-standard` runs the default `standard` scenario set
- Real long-term scenarios assume `.cache/qw35/model-cache/Qwen3.5-2B-text.qw35` exists
- Use `BENCH_STANDARD_ARGS='--scenario tiny-ref-pp16'` for a tiny smoke-only run
- The persisted JSON records machine metadata, git revision, build mode, raw stdout/stderr, and parsed metrics
