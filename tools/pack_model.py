#!/usr/bin/env python3
import argparse
import json
import struct
from pathlib import Path
from typing import Iterable, Optional


PACK_MAGIC = 0x515733355041434B
SECTION_METADATA = 1
SECTION_TENSOR_TABLE = 2
SECTION_TENSOR_DATA = 3
SECTION_TOKENIZER = 4
SECTION_CHAT_TEMPLATE = 5
TENSOR_DTYPE_F32 = 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pack Qwen3.5 assets into qw35 format.")
    parser.add_argument("--hf-dir", help="Path to a local Hugging Face model directory.")
    parser.add_argument("--out", help="Output qw35 pack path.")
    parser.add_argument("--out-dir", help="Output directory for generated artifacts.")
    parser.add_argument("--chat-meta-out", help="Optional JSON file for flattened chat metadata.")
    parser.add_argument("--text-only", action="store_true", help="Export only text model assets.")
    return parser


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def load_tokenizer_assets(hf_dir: Path) -> tuple[list[str], list[str], dict]:
    vocab = json.loads((hf_dir / "vocab.json").read_text())
    inverse_vocab = [""] * (max(vocab.values()) + 1)
    for token, idx in vocab.items():
        inverse_vocab[idx] = token

    merges_path = hf_dir / "merges.txt"
    merges = []
    if merges_path.exists():
        merges = [
            line.strip()
            for line in merges_path.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]

    tokenizer_cfg = {}
    tokenizer_cfg_path = hf_dir / "tokenizer_config.json"
    if tokenizer_cfg_path.exists():
        tokenizer_cfg = json.loads(tokenizer_cfg_path.read_text())

    return inverse_vocab, merges, tokenizer_cfg


def build_tokenizer_blob(tokens: list[str], merges: list[str]) -> bytes:
    lines = ["QW35TOK1", f"vocab_size {len(tokens)}", f"merge_count {len(merges)}"]
    lines.extend(f"{idx}\t{token}" for idx, token in enumerate(tokens))
    return ("\n".join(lines) + "\n").encode("utf-8")


def export_tokenizer(hf_dir: Path, out_dir: Path, chat_meta_out: Optional[Path] = None) -> None:
    tokens, merges, tokenizer_cfg = load_tokenizer_assets(hf_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokenizer.qw35tok").write_bytes(build_tokenizer_blob(tokens, merges))

    meta = {
        "special_tokens_map": tokenizer_cfg.get("added_tokens_decoder", {}),
        "chat_template": tokenizer_cfg.get("chat_template", ""),
        "eos_token": tokenizer_cfg.get("eos_token"),
        "add_generation_prompt": True,
    }
    meta_path = chat_meta_out or (out_dir / "tokenizer_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def build_layer_types(config: dict) -> list[int]:
    num_hidden_layers = int(config.get("num_hidden_layers", 0))
    interval = int(config.get("full_attention_interval", 4) or 4)
    if num_hidden_layers <= 0:
        return [0] * 64

    layer_types = [0] * 64
    explicit = config.get("layer_types")
    if isinstance(explicit, list):
        for idx, layer_type in enumerate(explicit[:64]):
            layer_types[idx] = int(layer_type)
        return layer_types

    for idx in range(min(num_hidden_layers, 64)):
        layer_types[idx] = 1 if (idx + 1) % interval == 0 else 0
    return layer_types


def infer_tensor_shape(name: str, flat_count: int, config: dict) -> list[int]:
    hidden = int(config["hidden_size"])
    vocab = int(config["vocab_size"])
    intermediate = int(config.get("intermediate_size", hidden))
    num_heads = int(config.get("num_attention_heads", 1))
    num_kv_heads = int(config.get("num_key_value_heads", 1))
    head_dim = int(config.get("head_dim", hidden // max(num_heads, 1)))
    linear_num_key_heads = int(config.get("linear_num_key_heads", 1))
    linear_num_value_heads = int(config.get("linear_num_value_heads", 1))
    linear_key_head_dim = int(config.get("linear_key_head_dim", 1))
    linear_value_head_dim = int(config.get("linear_value_head_dim", 1))
    linear_conv_kernel_dim = int(config.get("linear_conv_kernel_dim", 2))
    key_dim = linear_num_key_heads * linear_key_head_dim
    value_dim = linear_num_value_heads * linear_value_head_dim
    conv_dim = key_dim * 2 + value_dim

    if name == "embedding":
        return [vocab, hidden]
    if name == "lm_head":
        return [vocab, hidden]
    if name == "final_norm.weight":
        return [hidden]
    if name.endswith(".attn_norm.weight") or name.endswith(".mlp_norm.weight"):
        return [hidden]
    if name.endswith(".full.q_proj"):
        return [2 * num_heads * head_dim, hidden]
    if name.endswith(".full.k_proj") or name.endswith(".full.v_proj"):
        return [num_kv_heads * head_dim, hidden]
    if name.endswith(".full.o_proj"):
        return [hidden, num_heads * head_dim]
    if name.endswith(".full.q_norm.weight") or name.endswith(".full.k_norm.weight"):
        return [head_dim]
    if name.endswith(".mlp.gate_proj") or name.endswith(".mlp.up_proj"):
        return [intermediate, hidden]
    if name.endswith(".mlp.down_proj"):
        return [hidden, intermediate]
    if name.endswith(".linear.in_proj_qkvz"):
        return [key_dim * 2 + value_dim * 2, hidden]
    if name.endswith(".linear.in_proj_ba"):
        return [linear_num_value_heads * 2, hidden]
    if name.endswith(".linear.conv1d_weight"):
        return [conv_dim, linear_conv_kernel_dim]
    if name.endswith(".linear.dt_bias") or name.endswith(".linear.a_log"):
        return [linear_num_value_heads]
    if name.endswith(".linear.norm.weight") or name.endswith(".linear.norm_weight"):
        return [linear_value_head_dim]
    if name.endswith(".linear.out_proj"):
        return [hidden, value_dim]

    return [flat_count]


def iter_weight_tensors(config: dict, weights: dict) -> Iterable[tuple[str, list[int], list[float]]]:
    for name, value in weights.items():
        if isinstance(value, dict):
            shape = [int(dim) for dim in value["shape"]]
            data = [float(x) for x in value["data"]]
        else:
            data = [float(x) for x in value]
            shape = infer_tensor_shape(name, len(data), config)
        yield name, shape, data


def build_metadata_blob(config: dict, vocab: dict, tokenizer_cfg: dict) -> bytes:
    layer_types = build_layer_types(config)
    eos_token = tokenizer_cfg.get("eos_token")
    eos_token_id = int(vocab.get(eos_token, 0)) if eos_token is not None else 0
    values = [
        int(config["vocab_size"]),
        int(config["hidden_size"]),
        int(config.get("intermediate_size", config["hidden_size"])),
        int(config.get("num_hidden_layers", 0)),
        int(config.get("num_attention_heads", 1)),
        int(config.get("num_key_value_heads", 1)),
        int(config.get("head_dim", config["hidden_size"])),
        int(config.get("linear_num_key_heads", 1)),
        int(config.get("linear_num_value_heads", 1)),
        int(config.get("linear_key_head_dim", 1)),
        int(config.get("linear_value_head_dim", 1)),
        int(config.get("linear_conv_kernel_dim", 2)),
        int(config.get("full_attention_interval", 4)),
        int(config.get("max_position_embeddings", 32768)),
        float(config.get("partial_rotary_factor", 0.25)),
        int(bool(config.get("tie_word_embeddings", True))),
        int(bool(config.get("attn_output_gate", True))),
        int(bool(config.get("mamba_ssm_fp32", True))),
        int(vocab.get("<bos>", 0)),
        eos_token_id,
        int(vocab.get("<pad>", 0)),
        int(vocab.get("<unk>", 0)),
    ]
    values.extend([0] * 8)
    values.extend(layer_types)
    return struct.pack("<14If79I", *values)


def build_chat_template_blob(tokenizer_cfg: dict) -> bytes:
    payload = {
        "chat_template": tokenizer_cfg.get("chat_template", ""),
        "eos_token": tokenizer_cfg.get("eos_token"),
        "added_tokens_decoder": tokenizer_cfg.get("added_tokens_decoder", {}),
        "add_generation_prompt": True,
    }
    return json.dumps(payload, sort_keys=True).encode("utf-8")


def build_pack(hf_dir: Path) -> bytes:
    config = json.loads((hf_dir / "config.json").read_text())
    weights = json.loads((hf_dir / "weights.json").read_text())
    vocab = json.loads((hf_dir / "vocab.json").read_text())
    tokens, merges, tokenizer_cfg = load_tokenizer_assets(hf_dir)
    metadata_blob = build_metadata_blob(config, vocab, tokenizer_cfg)
    tokenizer_blob = build_tokenizer_blob(tokens, merges)
    chat_blob = build_chat_template_blob(tokenizer_cfg)

    tensor_entries = []
    tensor_data = bytearray()
    for name, shape, data in iter_weight_tensors(config, weights):
        raw = struct.pack(f"<{len(data)}f", *data)
        tensor_entries.append(
            struct.pack(
                "<64sII6Q",
                name.encode("utf-8"),
                TENSOR_DTYPE_F32,
                len(shape),
                *(shape + [0] * (4 - len(shape))),
                len(tensor_data),
                len(raw),
            )
        )
        tensor_data.extend(raw)

    tensor_table_blob = b"".join(tensor_entries)
    header_size = 32
    section_count = 5
    section_table_size = section_count * 24
    cursor = align_up(header_size + section_table_size, 64)

    metadata_offset = cursor
    cursor = align_up(cursor + len(metadata_blob), 64)
    tensor_table_offset = cursor
    cursor = align_up(cursor + len(tensor_table_blob), 64)
    tensor_data_offset = cursor
    cursor = align_up(cursor + len(tensor_data), 64)
    tokenizer_offset = cursor
    cursor = align_up(cursor + len(tokenizer_blob), 64)
    chat_offset = cursor
    cursor = align_up(cursor + len(chat_blob), 64)

    sections = [
        (SECTION_METADATA, metadata_offset, len(metadata_blob)),
        (SECTION_TENSOR_TABLE, tensor_table_offset, len(tensor_table_blob)),
        (SECTION_TENSOR_DATA, tensor_data_offset, len(tensor_data)),
        (SECTION_TOKENIZER, tokenizer_offset, len(tokenizer_blob)),
        (SECTION_CHAT_TEMPLATE, chat_offset, len(chat_blob)),
    ]

    out = bytearray(cursor)
    struct.pack_into(
        "<QQQQ",
        out,
        0,
        PACK_MAGIC,
        1,
        len(tensor_entries),
        len(sections),
    )
    section_cursor = header_size
    for kind, offset, size in sections:
        struct.pack_into("<IIQQ", out, section_cursor, kind, 0, offset, size)
        section_cursor += 24

    out[metadata_offset:metadata_offset + len(metadata_blob)] = metadata_blob
    out[tensor_table_offset:tensor_table_offset + len(tensor_table_blob)] = tensor_table_blob
    out[tensor_data_offset:tensor_data_offset + len(tensor_data)] = tensor_data
    out[tokenizer_offset:tokenizer_offset + len(tokenizer_blob)] = tokenizer_blob
    out[chat_offset:chat_offset + len(chat_blob)] = chat_blob
    return bytes(out)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    hf_dir = Path(args.hf_dir) if args.hf_dir else None
    if hf_dir and args.out_dir:
        export_tokenizer(
            hf_dir,
            Path(args.out_dir),
            Path(args.chat_meta_out) if args.chat_meta_out else None,
        )
    if hf_dir and args.out:
        Path(args.out).write_bytes(build_pack(hf_dir))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
