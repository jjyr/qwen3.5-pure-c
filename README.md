# qw35

Pure C runtime experiments for Qwen3.5-style text inference on Apple Silicon.

## Current Status

- Pure C public runtime and minimal CLI
- Synthetic `QW35TINY1` integration format for end-to-end testing
- `QW35TOK1` tokenizer format and toy tokenizer loader
- Reference, `Accelerate`, and thin `Metal` backend entry points
- Per-layer kernels for gated full-attention and gated linear-attention in small test configurations

## Build

```bash
PYTHONPATH=/Users/jjy/Workspace/qwen3.5-pure-c/.tooling/cmake \
/Users/jjy/Workspace/qwen3.5-pure-c/.tooling/cmake/bin/cmake -S . -B build \
  -DQW35_ENABLE_ACCELERATE=ON -DQW35_ENABLE_METAL=ON

PYTHONPATH=/Users/jjy/Workspace/qwen3.5-pure-c/.tooling/cmake \
/Users/jjy/Workspace/qwen3.5-pure-c/.tooling/cmake/bin/cmake --build build
```

## Run

```bash
./build/qw35_cli --model tests/fixtures/tiny_model.qw35 --prompt hello --max-new-tokens 1
```
