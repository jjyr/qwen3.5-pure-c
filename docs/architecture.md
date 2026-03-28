# Architecture

## Runtime Layers

- `src/runtime/` handles model/session/tokenizer/sampler entry points.
- `src/model/` contains the per-layer kernels: gated full-attention, gated linear-attention, MLP, RMSNorm, and RoPE.
- `src/backend/` provides interchangeable math backends. The reference backend is always available. `Accelerate` and `Metal` are optional.

## Model Formats

- `QW35PACK` is the active sectioned binary pack format.
  - metadata section: serialized model config and layer schedule
  - tensor table section: fixed-width tensor descriptors with names, dtype, rank, dims, and data offsets
  - tensor data section: packed float tensors
  - tokenizer section: embedded `QW35TOK1` blob
  - chat template section: flattened JSON payload
- `QW35TINY1` remains a legacy synthetic text format for older unit tests.
- `QW35TOK1` is the tokenizer asset format used both on disk and inside `QW35PACK`.

## Execution Pipeline

- `session_open` loads a pack, resolves tensor pointers, and materializes packed decoder layer descriptors.
- `session_prefill_*` tokenizes input, runs the prompt through the packed runtime, updates cache state, and stores logits for the next token.
- `session_decode_next` samples from stored logits, feeds the sampled token back through the model, and refreshes the decode state for the next step.
- The packed executor currently supports:
  - zero-layer packs
  - packed full-attention decoder layers with residual + MLP shell
  - packed linear-attention decoder layers through the same session state machinery

## Cache Layout

- Full-attention uses a KV cache with shape `(seq, kv_heads, head_dim)`.
- Linear-attention uses:
  - a depthwise convolution state of shape `(conv_dim, kernel)`
  - a recurrent state of shape `(heads, key_dim, value_dim)`

## Backend Selection

- `ref`: scalar correctness backend
- `accelerate`: Apple `Accelerate` matmul path
- `metal`: thin Objective-C++ bridge for device detection and future GPU kernels
