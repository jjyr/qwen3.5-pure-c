# Qwen3.5-2B Pure C Text Runtime Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a text-only `Qwen3.5-2B` inference library with a pure C public runtime, a minimal CLI, an offline Hugging Face packer, and an Apple Silicon-first backend using `Accelerate` before adding a thin Objective-C `Metal` bridge.

**Architecture:** Keep the runtime ABI pure C and move all Hugging Face parsing into offline Python tooling. The runtime executes two decoder layer kinds: gated full-attention layers with KV cache and gated linear-attention layers with convolution plus recurrent state. First make a scalar/reference backend pass all tests, then switch matmul and vector math to `Accelerate`, and only after parity is stable add an optional `Metal` backend behind the same C backend interface.

**Tech Stack:** `C17`, `CMake`, `ctest`, Apple `Accelerate` (`BLAS`, `vDSP`, `vForce`), thin Objective-C++ bridge for `Metal`, Python 3.11 tooling for `safetensors` and Hugging Face parity checks.

---

## Scope And Constraints

- This plan assumes the repository is currently empty and not yet a git repository.
- The first shipping target is `text-only`; do not implement the vision encoder, image tokens, or multimodal preprocessing in this plan.
- The first correctness target is `batch=1`, `single-session`, `greedy/top-k/top-p`, and `max context = 32K`.
- Treat `A_log`, `dt_bias`, recurrent state, and normalization math as `float32` even if packed weights are lower precision.
- Use `@superpowers:test-driven-development` during execution.
- After Task 1 creates the initial git history, use `@superpowers:using-git-worktrees` before continuing major implementation.
- Before claiming any milestone is complete, use `@superpowers:verification-before-completion`.

## Proposed Repository Layout

```text
.
├── CMakeLists.txt
├── README.md
├── cmake/
├── docs/
│   ├── architecture.md
│   ├── specs/qw35-pack-format.md
│   └── plans/2026-03-29-qwen35-2b-pure-c-text-runtime.md
├── include/qw35/
│   ├── qw35.h
│   ├── backend.h
│   ├── cache.h
│   ├── model.h
│   ├── model_config.h
│   ├── pack.h
│   ├── sampler.h
│   ├── session.h
│   └── tokenizer.h
├── src/
│   ├── cli/main.c
│   ├── core/
│   ├── backend/
│   ├── model/
│   └── runtime/
├── tests/
│   ├── fixtures/
│   ├── python/
│   └── unit/
└── tools/
    ├── requirements.txt
    ├── pack_model.py
    └── golden_hf.py
```

### Task 1: Bootstrap The Repository, Build, And Test Harness

**Files:**
- Create: `CMakeLists.txt`
- Create: `README.md`
- Create: `include/qw35/qw35.h`
- Create: `src/qw35.c`
- Create: `src/cli/main.c`
- Create: `tests/unit/test_public_api.c`

**Step 1: Write the failing test**

```c
#include "qw35/qw35.h"
#include <assert.h>
#include <string.h>

int main(void) {
    assert(strcmp(qw35_version_string(), "0.1.0") == 0);
    assert(strcmp(qw35_status_string(QW35_OK), "QW35_OK") == 0);
    return 0;
}
```

**Step 2: Run test to verify it fails**

Run: `cc tests/unit/test_public_api.c -Iinclude -o /tmp/test_public_api`
Expected: FAIL with `qw35/qw35.h file not found`

**Step 3: Write minimal implementation**

```c
typedef enum qw35_status_e {
    QW35_OK = 0,
    QW35_ERR_INVALID_ARGUMENT = 1,
} qw35_status_t;

const char *qw35_version_string(void) { return "0.1.0"; }

const char *qw35_status_string(qw35_status_t status) {
    switch (status) {
    case QW35_OK: return "QW35_OK";
    case QW35_ERR_INVALID_ARGUMENT: return "QW35_ERR_INVALID_ARGUMENT";
    default: return "QW35_ERR_UNKNOWN";
    }
}
```

Also create a minimal `CMakeLists.txt` that:
- configures a static library target `qw35`
- configures a CLI target `qw35_cli`
- configures a unit test target `test_public_api`
- enables `ctest`

**Step 4: Run test to verify it passes**

Run: `git init -b main && cmake -S . -B build && cmake --build build && ctest --test-dir build --output-on-failure`
Expected: PASS with `test_public_api` green

**Step 5: Commit**

```bash
git add CMakeLists.txt README.md include/qw35/qw35.h src/qw35.c src/cli/main.c tests/unit/test_public_api.c
git commit -m "chore: bootstrap pure c runtime skeleton"
```

### Task 2: Define Static Model Metadata And Layer Scheduling

**Files:**
- Create: `include/qw35/model_config.h`
- Create: `src/model/model_config.c`
- Create: `tests/unit/test_model_config.c`

**Step 1: Write the failing test**

```c
#include "qw35/model_config.h"
#include <assert.h>

int main(void) {
    qw35_model_config_t cfg = {0};
    cfg.num_hidden_layers = 24;
    cfg.full_attention_interval = 4;
    qw35_build_layer_schedule(&cfg);
    assert(cfg.layer_types[0] == QW35_LAYER_LINEAR_ATTENTION);
    assert(cfg.layer_types[3] == QW35_LAYER_FULL_ATTENTION);
    assert(cfg.layer_types[23] == QW35_LAYER_FULL_ATTENTION);
    return 0;
}
```

**Step 2: Run test to verify it fails**

Run: `cc tests/unit/test_model_config.c -Iinclude -o /tmp/test_model_config`
Expected: FAIL with `qw35/model_config.h file not found`

**Step 3: Write minimal implementation**

```c
typedef enum qw35_layer_type_e {
    QW35_LAYER_LINEAR_ATTENTION = 0,
    QW35_LAYER_FULL_ATTENTION = 1,
} qw35_layer_type_t;

typedef struct qw35_model_config_s {
    uint32_t num_hidden_layers;
    uint32_t full_attention_interval;
    qw35_layer_type_t layer_types[64];
} qw35_model_config_t;

void qw35_build_layer_schedule(qw35_model_config_t *cfg) {
    for (uint32_t i = 0; i < cfg->num_hidden_layers; ++i) {
        cfg->layer_types[i] = ((i + 1) % cfg->full_attention_interval == 0)
            ? QW35_LAYER_FULL_ATTENTION
            : QW35_LAYER_LINEAR_ATTENTION;
    }
}
```

Include explicit fields for the values already known from the model card and config:
- `hidden_size = 2048`
- `num_hidden_layers = 24`
- `num_attention_heads = 8`
- `num_key_value_heads = 2`
- `head_dim = 256`
- `linear_num_key_heads = 16`
- `linear_num_value_heads = 16`
- `linear_key_head_dim = 128`
- `linear_value_head_dim = 128`
- `linear_conv_kernel_dim = 4`
- `full_attention_interval = 4`
- `partial_rotary_factor = 0.25`
- `intermediate_size = 6144`
- `max_position_embeddings = 262144`
- `vocab_size = 248320`
- `tie_word_embeddings = true`
- `attn_output_gate = true`
- `mamba_ssm_dtype = float32`

**Step 4: Run test to verify it passes**

Run: `cmake --build build && ctest --test-dir build -R model_config --output-on-failure`
Expected: PASS

**Step 5: Commit**

```bash
git add include/qw35/model_config.h src/model/model_config.c tests/unit/test_model_config.c
git commit -m "feat: add static qwen3.5 text model config"
```

### Task 3: Specify The Packed Model Format And Runtime Reader

**Files:**
- Create: `docs/specs/qw35-pack-format.md`
- Create: `include/qw35/pack.h`
- Create: `src/runtime/pack_reader.c`
- Create: `tests/unit/test_pack_reader.c`

**Step 1: Write the failing test**

```c
#include "qw35/pack.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    FILE *fp = fopen("/tmp/minimal.qw35", "wb");
    assert(fp != NULL);
    uint64_t header[4] = {
        0x515733355041434Bull, /* "QW35PACK" */
        1ull,                  /* version */
        0ull,                  /* tensor_count */
        0ull,                  /* section_count */
    };
    fwrite(header, sizeof(header), 1, fp);
    fclose(fp);

    qw35_pack_header_t out = {0};
    assert(qw35_pack_read_header("/tmp/minimal.qw35", &out) == QW35_OK);
    assert(out.version == 1);
    return 0;
}
```

**Step 2: Run test to verify it fails**

Run: `cc tests/unit/test_pack_reader.c -Iinclude -o /tmp/test_pack_reader`
Expected: FAIL with `qw35/pack.h file not found`

**Step 3: Write minimal implementation**

```c
typedef struct qw35_pack_header_s {
    uint64_t magic;
    uint64_t version;
    uint64_t tensor_count;
    uint64_t section_count;
} qw35_pack_header_t;

qw35_status_t qw35_pack_read_header(const char *path, qw35_pack_header_t *out);
```

Document the format in `docs/specs/qw35-pack-format.md` with:
- magic and version
- metadata section
- tensor table
- tensor data section
- tokenizer section
- chat template section
- alignment rule: `64-byte`
- endianness rule: `little-endian only`

**Step 4: Run test to verify it passes**

Run: `cmake --build build && ctest --test-dir build -R pack_reader --output-on-failure`
Expected: PASS

**Step 5: Commit**

```bash
git add docs/specs/qw35-pack-format.md include/qw35/pack.h src/runtime/pack_reader.c tests/unit/test_pack_reader.c
git commit -m "feat: define model pack format and reader"
```

### Task 4: Add Python Tooling For Packing And Hugging Face Golden Dumps

**Files:**
- Create: `tools/requirements.txt`
- Create: `tools/pack_model.py`
- Create: `tools/golden_hf.py`
- Create: `tests/python/test_tools_smoke.py`

**Step 1: Write the failing test**

```python
from pathlib import Path
import subprocess

def test_pack_model_has_help():
    result = subprocess.run(
        ["python3", "tools/pack_model.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--hf-dir" in result.stdout

def test_golden_hf_has_help():
    result = subprocess.run(
        ["python3", "tools/golden_hf.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--out-dir" in result.stdout
```

**Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/python/test_tools_smoke.py -q`
Expected: FAIL with `can't open file 'tools/pack_model.py'`

**Step 3: Write minimal implementation**

```python
import argparse

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-dir")
    parser.add_argument("--out-dir")
    parser.parse_args()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
```

`tools/requirements.txt` should include:
- `safetensors`
- `torch`
- `transformers`
- `pytest`

`tools/golden_hf.py` should support two early modes:
- `dump-config`
- `dump-tokenizer-meta`

Do not implement full weight packing in this task.

**Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/python/test_tools_smoke.py -q`
Expected: PASS

**Step 5: Commit**

```bash
git add tools/requirements.txt tools/pack_model.py tools/golden_hf.py tests/python/test_tools_smoke.py
git commit -m "feat: add offline tooling entry points"
```

### Task 5: Implement Runtime Tokenizer And Tokenizer Export

**Files:**
- Create: `include/qw35/tokenizer.h`
- Create: `src/runtime/tokenizer.c`
- Modify: `tools/pack_model.py`
- Create: `tests/unit/test_tokenizer.c`
- Create: `tests/fixtures/tokenizer_toy.qw35tok`

**Step 1: Write the failing test**

```c
#include "qw35/tokenizer.h"
#include <assert.h>

int main(void) {
    qw35_tokenizer_t tok = {0};
    assert(qw35_tokenizer_load("tests/fixtures/tokenizer_toy.qw35tok", &tok) == QW35_OK);
    int ids[16] = {0};
    size_t n = 0;
    assert(qw35_tokenizer_encode(&tok, "hello world", ids, 16, &n) == QW35_OK);
    assert(n > 0);
    return 0;
}
```

**Step 2: Run test to verify it fails**

Run: `cc tests/unit/test_tokenizer.c -Iinclude -o /tmp/test_tokenizer`
Expected: FAIL with `qw35/tokenizer.h file not found`

**Step 3: Write minimal implementation**

```c
typedef struct qw35_tokenizer_s {
    uint32_t vocab_size;
    uint32_t merge_count;
    /* add arrays for vocab entries and merge ranks */
} qw35_tokenizer_t;

qw35_status_t qw35_tokenizer_load(const char *path, qw35_tokenizer_t *out);
qw35_status_t qw35_tokenizer_encode(
    const qw35_tokenizer_t *tok,
    const char *text,
    int *out_ids,
    size_t out_capacity,
    size_t *out_count);
```

Also extend `tools/pack_model.py` so it can:
- read `vocab.json`
- read `merges.txt`
- serialize a compact tokenizer blob used by `qw35_tokenizer_load`
- capture special tokens and a flattened chat template string

Keep the first tokenizer fixture tiny and synthetic; do not use the real Qwen tokenizer until the toy test passes.

**Step 4: Run test to verify it passes**

Run: `cmake --build build && ctest --test-dir build -R tokenizer --output-on-failure`
Expected: PASS on the toy tokenizer

**Step 5: Commit**

```bash
git add include/qw35/tokenizer.h src/runtime/tokenizer.c tools/pack_model.py tests/unit/test_tokenizer.c tests/fixtures/tokenizer_toy.qw35tok
git commit -m "feat: add packed tokenizer loader and toy bpe encode path"
```

### Task 6: Add Backend Abstraction And Scalar Reference Math

**Files:**
- Create: `include/qw35/backend.h`
- Create: `src/backend/backend_ref.c`
- Create: `src/core/math_ref.c`
- Create: `tests/unit/test_math_ref.c`

**Step 1: Write the failing test**

```c
#include "qw35/backend.h"
#include <assert.h>

int main(void) {
    float x[4] = {1.f, 2.f, 3.f, 4.f};
    float y[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    assert(qw35_ref_dot_f32(x, y, 4) == 5.0f);
    return 0;
}
```

**Step 2: Run test to verify it fails**

Run: `cc tests/unit/test_math_ref.c -Iinclude -o /tmp/test_math_ref`
Expected: FAIL with `qw35/backend.h file not found`

**Step 3: Write minimal implementation**

```c
typedef enum qw35_backend_kind_e {
    QW35_BACKEND_REF = 0,
    QW35_BACKEND_ACCELERATE = 1,
    QW35_BACKEND_METAL = 2,
} qw35_backend_kind_t;

float qw35_ref_dot_f32(const float *x, const float *y, size_t n) {
    float acc = 0.0f;
    for (size_t i = 0; i < n; ++i) acc += x[i] * y[i];
    return acc;
}
```

Also define a backend vtable for:
- `gemm_f32`
- `gemm_f16_f32accum`
- `rmsnorm_f32`
- `silu_f32`
- `softmax_f32`
- `rope_apply_f32`

Do not optimize yet. Correctness only.

**Step 4: Run test to verify it passes**

Run: `cmake --build build && ctest --test-dir build -R math_ref --output-on-failure`
Expected: PASS

**Step 5: Commit**

```bash
git add include/qw35/backend.h src/backend/backend_ref.c src/core/math_ref.c tests/unit/test_math_ref.c
git commit -m "feat: add backend abstraction and reference math"
```

### Task 7: Implement RMSNorm, RoPE, And Gated MLP

**Files:**
- Create: `src/model/rmsnorm.c`
- Create: `src/model/rope.c`
- Create: `src/model/mlp.c`
- Create: `tests/unit/test_rmsnorm.c`
- Create: `tests/unit/test_rope.c`
- Create: `tests/unit/test_mlp.c`

**Step 1: Write the failing tests**

```c
/* test_rmsnorm.c */
assert(qw35_rmsnorm_f32(in, weight, 4, 1e-6f, out) == QW35_OK);
assert(fabsf(out[0] - expected0) < 1e-5f);

/* test_rope.c */
assert(qw35_apply_rope_f32(q, k, cos, sin, 2, 16, 8) == QW35_OK);

/* test_mlp.c */
assert(qw35_mlp_forward(&ctx, input, output) == QW35_OK);
```

**Step 2: Run tests to verify they fail**

Run: `cmake --build build && ctest --test-dir build -R "rmsnorm|rope|mlp" --output-on-failure`
Expected: FAIL because symbols are missing

**Step 3: Write minimal implementation**

```c
qw35_status_t qw35_rmsnorm_f32(
    const float *x, const float *weight, size_t n, float eps, float *out);

qw35_status_t qw35_apply_rope_f32(
    float *q, float *k, const float *cos, const float *sin,
    size_t num_heads, size_t head_dim, size_t rotary_dim);

qw35_status_t qw35_mlp_forward(
    const qw35_mlp_layer_t *layer, const float *input, float *output);
```

Implementation rules:
- match Qwen-style RMSNorm where the learned weight is applied as `1 + weight`
- apply RoPE only to the first `rotary_dim`
- use `silu(gate_proj(x)) * up_proj(x)` before `down_proj`

**Step 4: Run tests to verify they pass**

Run: `cmake --build build && ctest --test-dir build -R "rmsnorm|rope|mlp" --output-on-failure`
Expected: PASS

**Step 5: Commit**

```bash
git add src/model/rmsnorm.c src/model/rope.c src/model/mlp.c tests/unit/test_rmsnorm.c tests/unit/test_rope.c tests/unit/test_mlp.c
git commit -m "feat: add normalization rope and mlp kernels"
```

### Task 8: Implement Gated Full-Attention With KV Cache

**Files:**
- Create: `include/qw35/cache.h`
- Create: `src/model/kv_cache.c`
- Create: `src/model/full_attention.c`
- Modify: `tools/golden_hf.py`
- Create: `tests/unit/test_full_attention.c`
- Create: `tests/fixtures/full_attention_case.bin`

**Step 1: Write the failing test**

```c
#include "qw35/cache.h"
#include "qw35/model.h"
#include <assert.h>

int main(void) {
    qw35_full_attention_fixture_t fx = {0};
    assert(qw35_load_full_attention_fixture("tests/fixtures/full_attention_case.bin", &fx) == QW35_OK);
    assert(qw35_full_attention_forward(&fx.layer, &fx.cache, fx.input, fx.output) == QW35_OK);
    assert(qw35_compare_f32(fx.output, fx.expected_output, fx.output_count, 1e-4f));
    return 0;
}
```

**Step 2: Run test to verify it fails**

Run: `cmake --build build && ctest --test-dir build -R full_attention --output-on-failure`
Expected: FAIL because fixture loader and forward path are missing

**Step 3: Write minimal implementation**

```c
typedef struct qw35_kv_cache_s {
    float *key;
    float *value;
    size_t length;
    size_t capacity;
} qw35_kv_cache_t;

qw35_status_t qw35_full_attention_forward(
    const qw35_full_attention_layer_t *layer,
    qw35_kv_cache_t *cache,
    const float *input,
    float *output);
```

Implementation rules:
- `q_proj` emits concatenated `query` and `gate`
- apply head-wise RMSNorm to `query` and `key`
- apply partial RoPE before cache update
- update KV cache on prefill and decode
- multiply attention output by `sigmoid(gate)` before `o_proj`

Also extend `tools/golden_hf.py` with a `dump-full-attention-case` mode that writes the binary fixture from Hugging Face.

**Step 4: Run test to verify it passes**

Run: `python3 tools/golden_hf.py dump-full-attention-case --out-dir tests/fixtures && cmake --build build && ctest --test-dir build -R full_attention --output-on-failure`
Expected: PASS against the dumped fixture

**Step 5: Commit**

```bash
git add include/qw35/cache.h src/model/kv_cache.c src/model/full_attention.c tools/golden_hf.py tests/unit/test_full_attention.c tests/fixtures/full_attention_case.bin
git commit -m "feat: add gated full attention and kv cache"
```

### Task 9: Implement Gated Linear-Attention With Convolution And Recurrent State

**Files:**
- Create: `src/model/linear_attention.c`
- Create: `src/model/causal_conv1d.c`
- Modify: `include/qw35/cache.h`
- Modify: `tools/golden_hf.py`
- Create: `tests/unit/test_linear_attention_prefill.c`
- Create: `tests/unit/test_linear_attention_decode.c`
- Create: `tests/fixtures/linear_attention_prefill.bin`
- Create: `tests/fixtures/linear_attention_decode.bin`

**Step 1: Write the failing tests**

```c
/* prefill */
assert(qw35_linear_attention_forward(&fx.layer, &fx.cache, fx.input, fx.output) == QW35_OK);
assert(qw35_compare_f32(fx.output, fx.expected_output, fx.output_count, 1e-4f));

/* decode */
assert(qw35_linear_attention_forward(&fx.layer, &fx.cache, fx.input_token, fx.output_token) == QW35_OK);
assert(qw35_compare_f32(fx.output_token, fx.expected_output_token, fx.output_count, 1e-4f));
```

**Step 2: Run tests to verify they fail**

Run: `cmake --build build && ctest --test-dir build -R "linear_attention" --output-on-failure`
Expected: FAIL because the linear-attention path is missing

**Step 3: Write minimal implementation**

```c
typedef struct qw35_linear_cache_s {
    float *conv_state;
    float *recurrent_state;
} qw35_linear_cache_t;

qw35_status_t qw35_linear_attention_forward(
    const qw35_linear_attention_layer_t *layer,
    qw35_linear_cache_t *cache,
    const float *input,
    float *output);
```

Implementation rules:
- `in_proj_qkvz` and `in_proj_ba` stay separate
- reorder projections exactly once before depthwise convolution
- use causal depthwise conv with kernel size `4`
- compute `beta = sigmoid(b)`
- compute `g = -exp(A_log) * softplus(a + dt_bias)` in `float32`
- keep the recurrent state in `float32`
- support both paths:
  - prefill path for `seq_len > 1`
  - recurrent decode path for `seq_len == 1`
- apply gated RMSNorm with `z` before `out_proj`

Also extend `tools/golden_hf.py` with:
- `dump-linear-attention-prefill-case`
- `dump-linear-attention-decode-case`

Do not quantize this path yet.

**Step 4: Run tests to verify they pass**

Run: `python3 tools/golden_hf.py dump-linear-attention-prefill-case --out-dir tests/fixtures && python3 tools/golden_hf.py dump-linear-attention-decode-case --out-dir tests/fixtures && cmake --build build && ctest --test-dir build -R "linear_attention" --output-on-failure`
Expected: PASS against both fixtures

**Step 5: Commit**

```bash
git add src/model/linear_attention.c src/model/causal_conv1d.c include/qw35/cache.h tools/golden_hf.py tests/unit/test_linear_attention_prefill.c tests/unit/test_linear_attention_decode.c tests/fixtures/linear_attention_prefill.bin tests/fixtures/linear_attention_decode.bin
git commit -m "feat: add gated linear attention with recurrent cache"
```

### Task 10: Assemble Decoder Blocks, Model Executor, And Session State

**Files:**
- Create: `include/qw35/model.h`
- Create: `include/qw35/session.h`
- Create: `src/model/model.c`
- Create: `src/runtime/session.c`
- Create: `tests/unit/test_tiny_model_decode.c`
- Create: `tests/fixtures/tiny_model.qw35`

**Step 1: Write the failing test**

```c
#include "qw35/session.h"
#include <assert.h>

int main(void) {
    qw35_session_t session = {0};
    assert(qw35_session_open("tests/fixtures/tiny_model.qw35", &session) == QW35_OK);
    assert(qw35_session_prefill_text(&session, "hello") == QW35_OK);
    assert(qw35_session_decode_next(&session) >= 0);
    return 0;
}
```

**Step 2: Run test to verify it fails**

Run: `cmake --build build && ctest --test-dir build -R tiny_model_decode --output-on-failure`
Expected: FAIL because model and session APIs do not exist

**Step 3: Write minimal implementation**

```c
typedef struct qw35_session_s {
    qw35_model_t model;
    qw35_tokenizer_t tokenizer;
    qw35_decode_state_t decode;
} qw35_session_t;

qw35_status_t qw35_session_open(const char *model_path, qw35_session_t *out);
qw35_status_t qw35_session_prefill_ids(qw35_session_t *session, const int *ids, size_t count);
int qw35_session_decode_next(qw35_session_t *session);
```

Implementation rules:
- embed tokens
- run all 24 layers according to `layer_types`
- keep a single shared runtime context for temporary buffers
- apply final RMSNorm and `lm_head`
- split prefill and single-token decode paths

`tests/fixtures/tiny_model.qw35` should be a tiny synthetic packed model generated by `tools/pack_model.py` from hand-authored metadata, not from the full Qwen checkpoint.

**Step 4: Run test to verify it passes**

Run: `cmake --build build && ctest --test-dir build -R tiny_model_decode --output-on-failure`
Expected: PASS on the synthetic model

**Step 5: Commit**

```bash
git add include/qw35/model.h include/qw35/session.h src/model/model.c src/runtime/session.c tests/unit/test_tiny_model_decode.c tests/fixtures/tiny_model.qw35
git commit -m "feat: add model executor and session state"
```

### Task 11: Add Sampling, Chat Formatting, And The Minimal CLI

**Files:**
- Create: `include/qw35/sampler.h`
- Create: `src/runtime/sampler.c`
- Modify: `src/cli/main.c`
- Modify: `tools/pack_model.py`
- Create: `tests/unit/test_sampler.c`
- Create: `tests/python/test_cli_smoke.py`

**Step 1: Write the failing tests**

```c
/* test_sampler.c */
assert(qw35_sample_greedy(logits, 4) == 2);

/* test_cli_smoke.py */
import subprocess
def test_cli_help():
    result = subprocess.run(["./build/qw35_cli", "--help"], capture_output=True, text=True, check=False)
    assert result.returncode == 0
    assert "--model" in result.stdout
```

**Step 2: Run tests to verify they fail**

Run: `cmake --build build && ctest --test-dir build -R sampler --output-on-failure && python3 -m pytest tests/python/test_cli_smoke.py -q`
Expected: FAIL because sampler symbols and CLI arguments are missing

**Step 3: Write minimal implementation**

```c
int qw35_sample_greedy(const float *logits, size_t n_vocab);
int qw35_sample_top_k_top_p(
    const float *logits, size_t n_vocab, int top_k, float top_p, uint64_t *rng_state);
```

`src/cli/main.c` should support:
- `--model <path>`
- `--prompt <text>`
- `--system <text>`
- `--max-new-tokens <n>`
- `--temperature <f>`
- `--top-k <n>`
- `--top-p <f>`
- `--stream`

Extend `tools/pack_model.py` so the packed metadata includes:
- EOS token ids
- chat prefix/suffix strings
- whether `add_generation_prompt` is required

**Step 4: Run tests to verify they pass**

Run: `cmake --build build && ctest --test-dir build -R sampler --output-on-failure && python3 -m pytest tests/python/test_cli_smoke.py -q`
Expected: PASS

**Step 5: Commit**

```bash
git add include/qw35/sampler.h src/runtime/sampler.c src/cli/main.c tools/pack_model.py tests/unit/test_sampler.c tests/python/test_cli_smoke.py
git commit -m "feat: add sampling and minimal chat cli"
```

### Task 12: Replace Reference Hot Paths With Accelerate

**Files:**
- Create: `src/backend/backend_accelerate.c`
- Modify: `include/qw35/backend.h`
- Modify: `CMakeLists.txt`
- Create: `tests/unit/test_backend_parity.c`
- Create: `tests/python/test_perf_smoke.py`

**Step 1: Write the failing tests**

```c
int main(void) {
    assert(qw35_backend_accelerate_available());
    assert(qw35_backend_parity_check() == QW35_OK);
    return 0;
}
```

```python
import subprocess

def test_cli_runs_with_accelerate_backend():
    result = subprocess.run(
        ["./build/qw35_cli", "--backend", "accelerate", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
```

**Step 2: Run tests to verify they fail**

Run: `cmake -S . -B build -DQW35_ENABLE_ACCELERATE=ON && cmake --build build && ctest --test-dir build -R backend_parity --output-on-failure && python3 -m pytest tests/python/test_perf_smoke.py -q`
Expected: FAIL because the Accelerate backend does not exist

**Step 3: Write minimal implementation**

```c
bool qw35_backend_accelerate_available(void) { return true; }
```

Then replace reference kernels with:
- `cblas_sgemm` for `gemm_f32`
- `cblas_gemm` or packed fallback for mixed precision if practical
- `vDSP` for reductions and vector multiply/add
- `vvexpf` and related `vForce` calls for exp-heavy paths if they simplify code

Do not add `Metal` in this task.

**Step 4: Run tests to verify they pass**

Run: `cmake -S . -B build -DQW35_ENABLE_ACCELERATE=ON && cmake --build build && ctest --test-dir build -R backend_parity --output-on-failure && python3 -m pytest tests/python/test_perf_smoke.py -q`
Expected: PASS with numerical parity to the reference backend

**Step 5: Commit**

```bash
git add src/backend/backend_accelerate.c include/qw35/backend.h CMakeLists.txt tests/unit/test_backend_parity.c tests/python/test_perf_smoke.py
git commit -m "feat: add accelerate backend for matmul and vector ops"
```

### Task 13: Add A Thin Objective-C Metal Bridge Behind The Same C Backend ABI

**Files:**
- Create: `src/backend/backend_metal.mm`
- Modify: `include/qw35/backend.h`
- Modify: `CMakeLists.txt`
- Create: `tests/unit/test_metal_backend_smoke.c`

**Step 1: Write the failing test**

```c
#include "qw35/backend.h"
#include <assert.h>

int main(void) {
    assert(qw35_backend_metal_available() || !qw35_backend_metal_available());
    return 0;
}
```

**Step 2: Run test to verify it fails**

Run: `cmake -S . -B build -DQW35_ENABLE_METAL=ON && cmake --build build && ctest --test-dir build -R metal_backend_smoke --output-on-failure`
Expected: FAIL because the Metal bridge target does not exist

**Step 3: Write minimal implementation**

```objective-c++
extern "C" bool qw35_backend_metal_available(void) {
    return MTLCreateSystemDefaultDevice() != nil;
}
```

Bridge rules:
- keep Objective-C confined to `backend_metal.mm`
- expose only C ABI functions to the rest of the project
- do not move scheduling logic or model code into Objective-C
- first implementation may be a no-op backend selector plus device detection

**Step 4: Run test to verify it passes**

Run: `cmake -S . -B build -DQW35_ENABLE_METAL=ON && cmake --build build && ctest --test-dir build -R metal_backend_smoke --output-on-failure`
Expected: PASS

**Step 5: Commit**

```bash
git add src/backend/backend_metal.mm include/qw35/backend.h CMakeLists.txt tests/unit/test_metal_backend_smoke.c
git commit -m "feat: add thin metal backend bridge"
```

### Task 14: Add Real Qwen3.5 Packing And End-To-End Parity Tests

**Files:**
- Modify: `tools/pack_model.py`
- Modify: `tools/golden_hf.py`
- Create: `tests/python/test_pack_real_model.py`
- Create: `tests/python/test_e2e_parity.py`
- Modify: `README.md`
- Create: `docs/architecture.md`

**Step 1: Write the failing tests**

```python
import subprocess

def test_pack_real_model_smoke(tmp_path):
    out = tmp_path / "qwen35.qw35"
    result = subprocess.run(
        [
            "python3", "tools/pack_model.py",
            "--hf-dir", "hf/Qwen3.5-2B",
            "--out", str(out),
            "--text-only",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert out.exists()

def test_e2e_parity_smoke(tmp_path):
    result = subprocess.run(
        [
            "python3", "tests/python/test_e2e_parity.py",
            "--model", "artifacts/Qwen3.5-2B-text.qw35",
            "--prompt", "Hello",
            "--tokens", "8",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
```

**Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/python/test_pack_real_model.py tests/python/test_e2e_parity.py -q`
Expected: FAIL because the full packer and parity harness do not exist

**Step 3: Write minimal implementation**

`tools/pack_model.py` must now:
- read the real Hugging Face `config.json`
- read the real tokenizer assets
- read `safetensors`
- emit only the text model weights needed for runtime
- persist metadata for:
  - layer types
  - RoPE settings
  - special token ids
  - EOS handling
  - chat formatting

`tools/golden_hf.py` must now:
- load the Hugging Face model in `language-model-only` mode
- emit final logits for a prompt
- optionally emit per-layer activations for debugging parity failures

`docs/architecture.md` must document:
- packed format layout
- runtime execution pipeline
- cache layout for both attention kinds
- backend selection order

**Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/python/test_pack_real_model.py tests/python/test_e2e_parity.py -q`
Expected: PASS with prompt-level parity checks

**Step 5: Commit**

```bash
git add tools/pack_model.py tools/golden_hf.py tests/python/test_pack_real_model.py tests/python/test_e2e_parity.py README.md docs/architecture.md
git commit -m "feat: pack qwen3.5 text weights and verify end to end parity"
```

## Verification Checklist

- `cmake -S . -B build -DQW35_ENABLE_ACCELERATE=ON`
- `cmake --build build`
- `ctest --test-dir build --output-on-failure`
- `python3 -m pytest tests/python -q`
- `./build/qw35_cli --model artifacts/Qwen3.5-2B-text.qw35 --prompt "Hello" --max-new-tokens 16 --stream`
- Compare runtime logits and sampled tokens against `tools/golden_hf.py` for at least:
  - empty system prompt
  - multi-turn chat prompt
  - long prefill then single-token decode

## Out Of Scope For This Plan

- vision encoder support
- multimodal prompt preprocessing
- MTP or speculative decoding
- batching across sessions
- beam search
- context lengths beyond `32K`
- quantization below `Q8` before parity is stable

## Implementation Notes

- Keep all runtime-visible headers in `include/qw35/`.
- Keep `Metal` isolated to one `.mm` file until profiling proves a larger bridge is necessary.
- Do not wire real-model tests into default `ctest`; keep them in Python smoke/parity jobs because they need Hugging Face assets.
- Prefer small synthetic fixtures for unit tests and reserve real checkpoints for the final parity task.
- If numerical drift appears in linear attention, check `float32` handling for `A_log`, `dt_bias`, recurrent state, and the gated RMSNorm path before changing algorithms.
