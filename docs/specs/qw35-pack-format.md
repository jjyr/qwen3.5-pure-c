# qw35 Pack Format

## Goals

- Keep the runtime loader simple and deterministic.
- Keep Hugging Face parsing out of the C runtime.
- Keep tensor lookup cheap and alignment predictable on Apple Silicon.

## File Header

All integers are little-endian.

```text
offset  size  field
0x00    8     magic = "QW35PACK"
0x08    8     version
0x10    8     tensor_count
0x18    8     section_count
```

## Sections

Each section entry stores:

```text
uint32_t kind
uint32_t reserved
uint64_t offset
uint64_t size
```

The initial section kinds are:

- `1`: metadata section
- `2`: tensor table section
- `3`: tensor data section
- `4`: tokenizer section
- `5`: chat template section

## Metadata Section

Contains a fixed-width `qw35_pack_metadata_t` payload:

```text
uint32_t vocab_size
uint32_t hidden_size
uint32_t intermediate_size
uint32_t num_hidden_layers
uint32_t num_attention_heads
uint32_t num_key_value_heads
uint32_t head_dim
uint32_t linear_num_key_heads
uint32_t linear_num_value_heads
uint32_t linear_key_head_dim
uint32_t linear_value_head_dim
uint32_t linear_conv_kernel_dim
uint32_t full_attention_interval
uint32_t max_position_embeddings
float    partial_rotary_factor
uint32_t tie_word_embeddings
uint32_t attn_output_gate
uint32_t mamba_ssm_fp32
uint32_t bos_token_id
uint32_t eos_token_id
uint32_t pad_token_id
uint32_t unk_token_id
uint32_t reserved[8]
uint32_t layer_types[64]
```

## Tensor Table

Each tensor record stores a fixed-width `qw35_pack_tensor_entry_t`:

```text
char     name[64]
uint32_t dtype
uint32_t rank
uint64_t dims[4]
uint64_t data_offset
uint64_t data_size
```

Current dtype support:

- `1`: `float32`

## Tensor Data

- Raw tensor bytes
- 64-byte aligned
- little-endian only

## Tokenizer Section

Contains the plain `QW35TOK1` tokenizer blob. The runtime can load the same tokenizer layout either from a standalone `.qw35tok` file or from this embedded section.

## Chat Template Section

Contains a flattened JSON payload with:

- `chat_template`
- `eos_token`
- `added_tokens_decoder`
- `add_generation_prompt`
