# Architecture

## Runtime Layers

- `src/runtime/` handles model/session/tokenizer/sampler entry points.
- `src/model/` contains the per-layer kernels: gated full-attention, gated linear-attention, MLP, RMSNorm, and RoPE.
- `src/backend/` provides interchangeable math backends. The reference backend is always available. `Accelerate` and `Metal` are optional.

## Model Formats

- `QW35PACK` is the planned general-purpose packed format for larger checkpoints.
- `QW35TINY1` is the current synthetic integration format used to exercise `session_open -> prefill -> decode`.
- `QW35TOK1` is the tokenizer asset format used by the runtime tokenizer loader.

## Cache Layout

- Full-attention uses a KV cache with shape `(seq, kv_heads, head_dim)`.
- Linear-attention uses:
  - a depthwise convolution state of shape `(conv_dim, kernel)`
  - a recurrent state of shape `(heads, key_dim, value_dim)`

## Backend Selection

- `ref`: scalar correctness backend
- `accelerate`: Apple `Accelerate` matmul path
- `metal`: thin Objective-C++ bridge for device detection and future GPU kernels
