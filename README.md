# qw35

Pure C (plus a little bit objective-C for metal) runtime experiments for Qwen3.5-style text inference on Apple Silicon.

## Current Status

- All production `.c`/`.h` files and C unit tests live at the repository top level
- Pure C public runtime and handwritten `Makefile`
- Sectioned `QW35PACK` binary loader with metadata, tensor table, tensor data, tokenizer, and chat-template sections
- Pack-backed model loads now use `mmap` when available, with malloc fallback for non-mappable paths
- Packed runtime execution path that can prefill prompts, maintain decode state, and step through packed decoder layers
- Bundled tiny `QW35PACK` fixture for smoke tests
- `QW35TOK1` tokenizer format and embedded tokenizer-section loader
- Reference, `Accelerate`, and first-phase hybrid `Metal` backend entry points
- Per-layer kernels for gated full-attention and gated linear-attention, plus packed full-layer decode coverage

## Build

```bash
make build
make test
```

## Convert A Model

The current offline converter is `tools/pack_model.py`.

It currently targets the text-only runtime path. Vision or multimodal assets are not supported.

Today it expects a local Hugging Face-style directory that already contains:

- `config.json`
- either `weights.json` or `model.safetensors*`
- `vocab.json`
- `tokenizer_config.json`
- optional `merges.txt`

The converter can now ingest standard Hugging Face `safetensors` text checkpoints for the current Qwen3.5 text-only path. It still does **not** support low-bit or third-party quantized formats such as `int8`, `int4`, `GPTQ`, `AWQ`, `GGUF`, or `GGML`.

Example conversion command:

```bash
python3 tools/pack_model.py \
  --hf-dir tests/fixtures/hf_tiny \
  --out build/hf_tiny.qw35 \
  --out-dir build/hf_tiny \
  --text-only
```

This produces:

- `build/hf_tiny.qw35`
- `build/hf_tiny/tokenizer.qw35tok`
- `build/hf_tiny/tokenizer_meta.json`

## Run A Model

The low-level CLI prints generated token IDs by default. It is useful for smoke tests and runtime debugging.

```bash
./build/qw35_cli --model build/hf_tiny.qw35 --prompt hello --max-new-tokens 1
```

For the bundled tiny fixture, the generated token ID should be `2`.

Useful CLI flags:

- `--model <path>`
- `--chat`
- `--interactive`
- `--stats`
- `--profile`
- `--prompt <text>`
- `--system <text>`
- `--max-new-tokens <n>`
- `--backend <name>`
- `--prefill-backend <name>`
- `--decode-backend <name>`
- `-ctk, --kv-type-k <f32|f16|bf16>`
- `-ctv, --kv-type-v <f32|f16|bf16>`
- `--stream`

For a pure C chat flow, pass `--chat`. The runtime wraps the prompt with the Qwen3.5 chat template in C, tokenizes it in C, and decodes generated text in C.

For an interactive REPL, add `--interactive`. In chat mode the same session stays alive across turns, so you can ask follow-up questions without restarting the process. Type `/exit` or `/quit` to stop.

For throughput reporting, add `--stats`. Each turn prints `prompt_tokens`, `generated_tokens`, `prefill_tok_s`, and `decode_tok_s` to `stderr`.

For runtime hotspot breakdowns, add `--profile`. The CLI and bench print separate `prefill` and `decode` summaries with high-level runtime buckets, backend op totals, and Metal copy/sync counters when the Metal backend is selected.

For repeatable performance measurements, use `qw35_bench`. It runs warmup iterations, repeats the same prompt multiple times, and reports per-run plus aggregate `prefill`, `decode`, `wall`, and `tok/s` statistics. Build a release binary with `make MODE=release build` when collecting timings you want to compare across runs.

By default, `qw35_bench` keeps sampling out of `decode_s` and `decode_tok_s` so backend comparisons stay stable. It reports sampling separately as `sample_s`. Pass `--include-sampling` to fold sampling back into the decode benchmark when you want an end-to-end decode rate.

For `llama-bench`-style comparisons, `qw35_bench` also accepts synthetic token-count inputs: `--n-prompt` for measured prompt-processing tokens, `--n-gen` for generated tokens, and `--n-depth` for unmeasured prefilled context depth. This lets you compare `pp` and `tg` style runs without depending on tokenizer output or prompt text content.

Example benchmark run:

```bash
./build/qw35_bench \
  --backend accelerate \
  --model .cache/qw35/model-cache/Qwen3.5-2B-text.qw35 \
  --prompt "Hello, who are you?" \
  --max-new-tokens 32 \
  --runs 5 \
  --warmup 1
```

Add `--profile --profile-json-out /tmp/qw35-profile.json` to emit a machine-readable JSON profile for the last measured run. The JSON includes `selected_backend`, `prefill_backend`, and `decode_backend` so mixed-policy runs stay explicit in saved artifacts.

For long-term performance tracking, use the Python benchmark standards runner. It keeps fixed scenario definitions in `benchmarks/scenarios.json`, persists run artifacts under `.cache/qw35/benchmarks/runs`, and can compare a fresh run against a saved baseline.

List the fixed scenarios:

```bash
python3 tools/benchmark_standard.py list
make bench-standard-list
```

Run the default `standard` scenario set and persist a JSON artifact:

```bash
make MODE=release bench-standard
```

Run a specific smoke scenario and write the artifact to a custom directory:

```bash
python3 tools/benchmark_standard.py run \
  --scenario tiny-ref-pp16 \
  --output-dir /tmp/qw35-benchmark-runs
```

Promote a saved run to a named baseline and compare later runs against it:

```bash
python3 tools/benchmark_standard.py baseline \
  --run .cache/qw35/benchmarks/runs/<timestamp>.json \
  --name local-release

python3 tools/benchmark_standard.py compare \
  --baseline .cache/qw35/benchmarks/baselines/local-release.json \
  --current .cache/qw35/benchmarks/runs/<timestamp>.json
```

The persisted JSON bundle records machine metadata, git revision, build mode, selected scenarios, raw stdout/stderr, and parsed summary metrics such as `prefill_tok_s_avg`, `decode_tok_s_avg`, `wall_s_avg`, `gflops`, and `avg_ms`. Regression checks use each scenario's configured metric policy from `benchmarks/scenarios.json`.

Examples that mirror `llama-bench` semantics:

```bash
./build/qw35_bench --model .cache/qw35/model-cache/Qwen3.5-2B-text.qw35 --backend accelerate --n-prompt 512 --n-gen 0 --runs 5 --warmup 1
./build/qw35_bench --model .cache/qw35/model-cache/Qwen3.5-2B-text.qw35 --backend accelerate --n-depth 512 --n-gen 128 --runs 5 --warmup 1
```

The CLI and bench accept `--backend ref`, `--backend accelerate`, and `--backend metal`. `--backend` sets both phases to the same runtime, while `--prefill-backend` and `--decode-backend` let you route prompt prefill and token decode separately. When the two phases differ, `qw35_bench` prints `backend=mixed` and records the per-phase backend names alongside the profile output.

The CLI and bench also accept llama.cpp-style KV cache type flags: `-ctk/--kv-type-k` for K-cache storage and `-ctv/--kv-type-v` for V-cache storage. The default remains `f32/f32` for compatibility, and mixed settings such as `--kv-type-k bf16 --kv-type-v f16` are supported.

`metal` is currently a hybrid backend. It keeps reused projection weights resident in cached `MTLBuffer`s, reuses staging buffers across calls, and now auto-dispatches `gemm_f32_nt`: wide batch projections that benchmark well on this machine stay on Metal/MPS, while short or medium shapes fall back to `Accelerate`. `gemv_f32` also stays on `Accelerate` by default because profiling showed the synchronous Metal path was dominated by GPU wait time in decode. The backend is still hybrid: many attention, normalization, softmax, and recurrent-state ops remain on CPU / `Accelerate`, and outputs are still copied back to CPU for the rest of the runtime.

If you want to experiment with the older Metal `gemv` path, set `QW35_METAL_GEMV=1` before launching `qw35_cli` or `qw35_bench`.
If you want to override `gemm_f32_nt` dispatch, set `QW35_METAL_GEMM_NT=1` to force the older always-Metal path or `QW35_METAL_GEMM_NT=0` to force `Accelerate`.

For chat-template benchmarking, add `--chat` and optionally `--system`.

Example with the local 2B model directory:

```bash
python3 tools/pack_model.py \
  --hf-dir ~/Models/Qwen3.5-2B \
  --out .cache/qw35/model-cache/Qwen3.5-2B-text.qw35 \
  --text-only

./build/qw35_cli \
  --chat \
  --model .cache/qw35/model-cache/Qwen3.5-2B-text.qw35 \
  --prompt "What is 2 plus 2?" \
  --max-new-tokens 32
```

Expected output:

```text
2 plus 2 equals **4**.
```

Interactive example:

```bash
./build/qw35_cli \
  --chat \
  --interactive \
  --stats \
  --model .cache/qw35/model-cache/Qwen3.5-2B-text.qw35 \
  --max-new-tokens 64
```

If you want a Python wrapper around the same packed model, `tools/chat.py` still works.

Example with the local 2B model directory:

```bash
python3 tools/pack_model.py \
  --hf-dir ~/Models/Qwen3.5-2B \
  --out /tmp/Qwen3.5-2B-text.qw35 \
  --out-dir /tmp/qwen35-2b-artifacts \
  --text-only

PYTHONPATH="$(pwd)/.tooling/py" python3 tools/chat.py \
  --model /tmp/Qwen3.5-2B-text.qw35 \
  --hf-dir ~/Models/Qwen3.5-2B \
  --prompt "What is 2 plus 2?" \
  --max-new-tokens 32
```

Expected output:

```text
2 plus 2 equals **4**.
```

## Quantization And Format Support

The current runtime and pack format only support float32 tensor payloads inside `QW35PACK`.

| Checkpoint / pack form | Convert | Run | Status |
| --- | --- | --- | --- |
| `QW35PACK` with float32 tensors | N/A | Yes | Supported for the current text-only decoder layout implemented by the runtime |
| Local Hugging Face-style directory with `weights.json` float arrays | Yes | Yes | Supported by `tools/pack_model.py` |
| Raw Hugging Face `safetensors` checkpoints for the current Qwen3.5 text path | Yes | Yes | Supported by the importer |
| `fp16` / `bf16` source checkpoints in standard HF `safetensors` form | Yes | Yes | Converted offline into float32 `QW35PACK` |
| `int8` / `int4` / GPTQ / AWQ / GGUF / GGML / MLX quantized checkpoints | No | No | Not implemented |
| Low-bit tensors stored directly inside `QW35PACK` | No | No | Not implemented; tensor dtype table currently defines only float32 |

Support status in plain terms:

- End-to-end text inference is supported for float32 `QW35PACK` models that match the currently implemented text-only decoder path.
- The packer supports both the legacy `weights.json` input path and standard Hugging Face `safetensors` import for the current Qwen3.5 text layout.
- Quantized model execution is not implemented in the runtime yet.

## Architecture

### Runtime Layout

- The repository uses a flat top-level C layout: production `.c`/`.h` files and C unit tests live in the repo root.
- Runtime entry points are split across top-level files such as `session.c`, `tokenizer.c`, `sampler.c`, and `pack_reader.c`.
- Per-layer kernels live in top-level files such as `full_attention.c`, `linear_attention.c`, `mlp.c`, `rmsnorm.c`, and `rope.c`.
- Backend-specific code lives in top-level files such as `backend_ref.c`, `backend_accelerate.c`, and `backend_metal.mm`.
- The supported build entrypoint is the handwritten `Makefile`.

### Model Formats

- `QW35PACK` is the active sectioned binary pack format.
  - metadata section: serialized model config and layer schedule
  - tensor table section: fixed-width tensor descriptors with names, dtype, rank, dims, and data offsets
  - tensor data section: packed float tensors
  - tokenizer section: embedded `QW35TOK1` blob
  - chat template section: flattened JSON payload
- `QW35TOK1` is the tokenizer asset format used both on disk and inside `QW35PACK`.

### Execution Pipeline

- `session_open` loads a pack, resolves tensor pointers, and materializes packed decoder layer descriptors.
- `session_prefill_*` tokenizes input, runs the prompt through the packed runtime, updates cache state, and stores logits for the next token.
- `session_decode_next` samples from stored logits, feeds the sampled token back through the model, and refreshes the decode state for the next step.
- The packed executor currently supports:
  - zero-layer packs
  - packed full-attention decoder layers with residual plus MLP shell
  - packed linear-attention decoder layers through the same session state machinery

### Cache Layout

- Full-attention uses a KV cache with shape `(seq, kv_heads, head_dim)`.
- Linear-attention uses:
  - a depthwise convolution state of shape `(conv_dim, kernel)`
  - a recurrent state of shape `(heads, key_dim, value_dim)`

### Backend Status

- `ref`: current scalar/reference execution path for end-to-end runtime tests
- `accelerate`: fully selectable from `qw35_cli` and `qw35_bench`; remains the CPU baseline on Apple Silicon
- `metal`: second-phase hybrid backend; cached weight buffers plus reusable staging reduce per-call allocation churn, `gemm_f32_nt` auto-dispatches between Metal/MPS and `Accelerate`, and unsupported ops intentionally fall back to `Accelerate`
