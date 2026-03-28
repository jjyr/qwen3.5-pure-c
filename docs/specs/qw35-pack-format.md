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

Contains the serialized model configuration:

- hidden size and intermediate size
- layer schedule
- RoPE settings
- special token ids
- cache-related flags

## Tensor Table

Each tensor record stores:

- tensor name offset and length
- dtype
- rank
- dimensions
- data offset into the tensor data section

## Tensor Data

- Raw tensor bytes
- 64-byte aligned
- little-endian only

## Tokenizer Section

Contains:

- vocabulary entries
- merge ranks
- special token map

## Chat Template Section

Contains a flattened runtime-friendly template representation:

- static prefix and suffix strings
- generation prompt marker
- EOS token list

