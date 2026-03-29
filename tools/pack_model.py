#!/usr/bin/env python3
import argparse
import base64
import json
import mmap
from math import prod
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Iterable, Optional

import numpy as np


PACK_MAGIC = 0x515733355041434B
SECTION_METADATA = 1
SECTION_TENSOR_TABLE = 2
SECTION_TENSOR_DATA = 3
SECTION_TOKENIZER = 4
SECTION_CHAT_TEMPLATE = 5
TENSOR_DTYPE_F32 = 1


@dataclass
class TensorSpec:
    name: str
    shape: list[int]
    data_size: int
    write_data: Callable[[BinaryIO], None]


@dataclass
class SafeTensorEntry:
    shard_path: Path
    dtype: str
    shape: list[int]
    data_start: int
    data_end: int


class SafeTensorResolver:
    def __init__(self, hf_dir: Path):
        self.hf_dir = hf_dir
        self.entries: dict[str, SafeTensorEntry] = {}
        self._files: dict[Path, BinaryIO] = {}
        self._mmaps: dict[Path, mmap.mmap] = {}
        self._load_entries()

    def _load_entries(self) -> None:
        index_path = self.hf_dir / "model.safetensors.index.json"
        if index_path.exists():
            weight_map = json.loads(index_path.read_text()).get("weight_map", {})
            shard_to_names: dict[str, list[str]] = {}
            for name, shard_name in weight_map.items():
                shard_to_names.setdefault(shard_name, []).append(name)
            for shard_name, names in shard_to_names.items():
                shard_path = self.hf_dir / shard_name
                header, data_base = load_safetensors_header(shard_path)
                for name in names:
                    entry = header.get(name)
                    if entry is None:
                        raise KeyError(f"missing tensor {name} in {shard_path}")
                    offsets = entry["data_offsets"]
                    self.entries[name] = SafeTensorEntry(
                        shard_path=shard_path,
                        dtype=str(entry["dtype"]),
                        shape=[int(dim) for dim in entry["shape"]],
                        data_start=data_base + int(offsets[0]),
                        data_end=data_base + int(offsets[1]),
                    )
            return

        shard_path = self.hf_dir / "model.safetensors"
        if not shard_path.exists():
            raise FileNotFoundError(f"no weights.json or safetensors file found under {self.hf_dir}")
        header, data_base = load_safetensors_header(shard_path)
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            offsets = entry["data_offsets"]
            self.entries[name] = SafeTensorEntry(
                shard_path=shard_path,
                dtype=str(entry["dtype"]),
                shape=[int(dim) for dim in entry["shape"]],
                data_start=data_base + int(offsets[0]),
                data_end=data_base + int(offsets[1]),
            )

    def close(self) -> None:
        for mm in self._mmaps.values():
            mm.close()
        for handle in self._files.values():
            handle.close()
        self._mmaps.clear()
        self._files.clear()

    def has(self, name: str) -> bool:
        return name in self.entries

    def shape(self, name: str) -> list[int]:
        return list(self.entries[name].shape)

    def _get_mmap(self, shard_path: Path) -> mmap.mmap:
        mm = self._mmaps.get(shard_path)
        if mm is None:
            handle = shard_path.open("rb")
            mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            self._files[shard_path] = handle
            self._mmaps[shard_path] = mm
        return mm

    def _slice(self, name: str) -> memoryview:
        entry = self.entries[name]
        mm = self._get_mmap(entry.shard_path)
        return memoryview(mm)[entry.data_start:entry.data_end]

    def load_f32(self, name: str) -> np.ndarray:
        entry = self.entries[name]
        raw = self._slice(name)
        array = decode_tensor_buffer(raw, entry.dtype)
        return np.asarray(array, dtype=np.float32).reshape(entry.shape)

    def write_f32(self, name: str, writer: BinaryIO) -> None:
        entry = self.entries[name]
        raw = self._slice(name)
        if entry.dtype == "F32":
            write_buffer(writer, raw)
            return
        if entry.dtype not in {"BF16", "F16"}:
            raise ValueError(f"unsupported safetensors dtype: {entry.dtype}")

        element_size = 2
        chunk_elements = 1 << 20
        chunk_bytes = chunk_elements * element_size
        for offset in range(0, len(raw), chunk_bytes):
            chunk = raw[offset:offset + chunk_bytes]
            decoded = decode_tensor_buffer(chunk, entry.dtype)
            writer.write(np.asarray(decoded, dtype="<f4").tobytes(order="C"))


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


def normalize_layer_type(value: object) -> int:
    if isinstance(value, str):
        if value == "linear_attention":
            return 0
        if value == "full_attention":
            return 1
        raise ValueError(f"unsupported layer type: {value}")
    return int(value)


def normalize_config(raw_config: dict) -> dict:
    config = dict(raw_config.get("text_config", raw_config))
    if "tie_word_embeddings" not in config and "tie_word_embeddings" in raw_config:
        config["tie_word_embeddings"] = raw_config["tie_word_embeddings"]

    rope_parameters = config.get("rope_parameters", {}) or {}
    if "partial_rotary_factor" not in config:
        config["partial_rotary_factor"] = rope_parameters.get("partial_rotary_factor", 0.25)
    if "rope_theta" not in config:
        config["rope_theta"] = rope_parameters.get("rope_theta", 10000.0)

    explicit_layer_types = config.get("layer_types")
    if isinstance(explicit_layer_types, list):
        config["layer_types"] = [normalize_layer_type(value) for value in explicit_layer_types]

    return config


def load_model_config(hf_dir: Path) -> dict:
    return normalize_config(json.loads((hf_dir / "config.json").read_text()))


def load_tokenizer_assets(hf_dir: Path) -> tuple[list[str], list[str], dict]:
    vocab = json.loads((hf_dir / "vocab.json").read_text())
    tokenizer_cfg = {}
    tokenizer_cfg_path = hf_dir / "tokenizer_config.json"
    if tokenizer_cfg_path.exists():
        tokenizer_cfg = json.loads(tokenizer_cfg_path.read_text())

    added_tokens = tokenizer_cfg.get("added_tokens_decoder", {})
    max_added_id = max((int(token_id) for token_id in added_tokens.keys()), default=-1)
    inverse_vocab = [""] * (max(max(vocab.values()), max_added_id) + 1)
    for token, idx in vocab.items():
        inverse_vocab[idx] = token
    for token_id, entry in added_tokens.items():
        inverse_vocab[int(token_id)] = str(entry["content"])

    merges_path = hf_dir / "merges.txt"
    merges = []
    if merges_path.exists():
        merges = [
            line.strip()
            for line in merges_path.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]

    return inverse_vocab, merges, tokenizer_cfg


def build_tokenizer_blob(tokens: list[str], merges: list[str], tokenizer_cfg: dict) -> bytes:
    vocab_lookup = {
        token: idx
        for idx, token in enumerate(tokens)
        if token
    }
    special_entries = sorted(
        (
            (
                int(token_id),
                str(entry["content"]),
                1 if bool(entry.get("special", False)) else 0,
            )
            for token_id, entry in tokenizer_cfg.get("added_tokens_decoder", {}).items()
        ),
        key=lambda item: item[0],
    )

    merge_rows: list[tuple[int, int, int, int]] = []
    for rank, merge in enumerate(merges):
        left, right = merge.split()
        merged = left + right
        if left not in vocab_lookup or right not in vocab_lookup or merged not in vocab_lookup:
            raise KeyError(f"failed to resolve tokenizer merge: {merge}")
        merge_rows.append((rank, vocab_lookup[left], vocab_lookup[right], vocab_lookup[merged]))

    lines = [
        "QW35TOK2",
        f"vocab_size {len(tokens)}",
        f"merge_count {len(merge_rows)}",
        f"special_count {len(special_entries)}",
    ]
    for idx, token in enumerate(tokens):
        encoded = base64.b64encode(token.encode("utf-8")).decode("ascii")
        lines.append(f"token {idx} {encoded}")
    for token_id, content, skip_decode in special_entries:
        encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
        lines.append(f"special {token_id} {skip_decode} {encoded}")
    for rank, left_id, right_id, merged_id in merge_rows:
        lines.append(f"merge {rank} {left_id} {right_id} {merged_id}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def export_tokenizer(hf_dir: Path, out_dir: Path, chat_meta_out: Optional[Path] = None) -> None:
    tokens, merges, tokenizer_cfg = load_tokenizer_assets(hf_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokenizer.qw35tok").write_bytes(build_tokenizer_blob(tokens, merges, tokenizer_cfg))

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
            layer_types[idx] = normalize_layer_type(layer_type)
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


def iter_weight_tensors(config: dict, weights: dict) -> Iterable[tuple[str, list[int], np.ndarray]]:
    for name, value in weights.items():
        if isinstance(value, dict):
            shape = [int(dim) for dim in value["shape"]]
            data = np.asarray(value["data"], dtype=np.float32)
        else:
            data = np.asarray(value, dtype=np.float32)
            shape = infer_tensor_shape(name, int(data.size), config)
        yield name, shape, data.reshape(shape)


def lookup_token_id(config: dict, tokenizer_cfg: dict, vocab: dict, token_key: str, default_name: str) -> int:
    token = tokenizer_cfg.get(token_key)
    if isinstance(token, str) and token in vocab:
        return int(vocab[token])

    id_key = f"{token_key}_id"
    if id_key in tokenizer_cfg:
        return int(tokenizer_cfg[id_key])
    if id_key in config:
        return int(config[id_key])
    return int(vocab.get(default_name, 0))


def build_metadata_blob(config: dict, vocab: dict, tokenizer_cfg: dict) -> bytes:
    layer_types = build_layer_types(config)
    rope_theta_bits = struct.unpack("<I", struct.pack("<f", float(config.get("rope_theta", 10000.0))))[0]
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
        lookup_token_id(config, tokenizer_cfg, vocab, "bos_token", "<bos>"),
        lookup_token_id(config, tokenizer_cfg, vocab, "eos_token", "<eos>"),
        lookup_token_id(config, tokenizer_cfg, vocab, "pad_token", "<pad>"),
        lookup_token_id(config, tokenizer_cfg, vocab, "unk_token", "<unk>"),
    ]
    values.extend([rope_theta_bits] + [0] * 7)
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


def make_raw_tensor_spec(name: str, shape: list[int], raw: bytes) -> TensorSpec:
    return TensorSpec(
        name=name,
        shape=list(shape),
        data_size=len(raw),
        write_data=lambda writer, raw=raw: writer.write(raw),
    )


def build_json_tensor_specs(config: dict, weights: dict) -> list[TensorSpec]:
    specs = []
    for name, shape, data in iter_weight_tensors(config, weights):
        raw = np.asarray(data, dtype="<f4").tobytes(order="C")
        specs.append(make_raw_tensor_spec(name, shape, raw))
    return specs


def build_direct_spec(resolver: SafeTensorResolver, target_name: str, source_name: str) -> TensorSpec:
    shape = resolver.shape(source_name)
    return TensorSpec(
        name=target_name,
        shape=shape,
        data_size=prod(shape) * 4,
        write_data=lambda writer, source_name=source_name: resolver.write_f32(source_name, writer),
    )


def build_concat_rows_spec(
    resolver: SafeTensorResolver,
    target_name: str,
    source_names: list[str],
) -> TensorSpec:
    source_shapes = [resolver.shape(name) for name in source_names]
    if not source_shapes:
        raise ValueError(f"no source tensors for {target_name}")
    output_shape = list(source_shapes[0])
    output_shape[0] = sum(shape[0] for shape in source_shapes)

    def write_data(writer: BinaryIO) -> None:
        arrays = [resolver.load_f32(name) for name in source_names]
        merged = np.concatenate(arrays, axis=0)
        writer.write(np.asarray(merged, dtype="<f4").tobytes(order="C"))

    return TensorSpec(
        name=target_name,
        shape=output_shape,
        data_size=prod(output_shape) * 4,
        write_data=write_data,
    )


def build_transformed_spec(
    resolver: SafeTensorResolver,
    target_name: str,
    source_name: str,
    transform: Callable[[np.ndarray], np.ndarray],
) -> TensorSpec:
    shape = resolver.shape(source_name)

    def write_data(writer: BinaryIO) -> None:
        array = resolver.load_f32(source_name)
        transformed = transform(array)
        writer.write(np.asarray(transformed, dtype="<f4").tobytes(order="C"))

    return TensorSpec(
        name=target_name,
        shape=shape,
        data_size=prod(shape) * 4,
        write_data=write_data,
    )


def build_conv1d_spec(
    resolver: SafeTensorResolver,
    target_name: str,
    source_name: str,
) -> TensorSpec:
    source_shape = resolver.shape(source_name)
    output_shape = list(source_shape)
    if len(output_shape) == 3 and output_shape[1] == 1:
        output_shape = [output_shape[0], output_shape[2]]

    def write_data(writer: BinaryIO) -> None:
        array = resolver.load_f32(source_name)
        if array.ndim == 3 and array.shape[1] == 1:
            array = array[:, 0, :]
        writer.write(np.asarray(array, dtype="<f4").tobytes(order="C"))

    return TensorSpec(
        name=target_name,
        shape=output_shape,
        data_size=prod(output_shape) * 4,
        write_data=write_data,
    )


def reorder_full_attention_q_proj_rows(
    rows: np.ndarray,
    num_attention_heads: int,
    head_dim: int,
) -> np.ndarray:
    rest_shape = rows.shape[1:]
    expected_rows = num_attention_heads * head_dim * 2
    if rows.shape[0] != expected_rows:
        raise ValueError(f"unexpected q_proj row count: {rows.shape[0]} != {expected_rows}")

    grouped = rows.reshape(num_attention_heads, 2, head_dim, *rest_shape)
    query = grouped[:, 0, :, :].reshape(num_attention_heads * head_dim, *rest_shape)
    gate = grouped[:, 1, :, :].reshape(num_attention_heads * head_dim, *rest_shape)
    return np.concatenate([query, gate], axis=0)


def build_hf_tensor_specs(config: dict, resolver: SafeTensorResolver) -> list[TensorSpec]:
    specs = [
        build_direct_spec(resolver, "embedding", "model.language_model.embed_tokens.weight"),
        build_direct_spec(resolver, "final_norm.weight", "model.language_model.norm.weight"),
    ]

    lm_head_candidates = [
        "lm_head.weight",
        "model.lm_head.weight",
        "model.language_model.lm_head.weight",
    ]
    for candidate in lm_head_candidates:
        if resolver.has(candidate):
            specs.append(build_direct_spec(resolver, "lm_head", candidate))
            break

    num_layers = int(config.get("num_hidden_layers", 0))
    layer_types = build_layer_types(config)
    for layer_index in range(num_layers):
        base = f"model.language_model.layers.{layer_index}"
        specs.append(build_direct_spec(
            resolver,
            f"layers.{layer_index}.attn_norm.weight",
            f"{base}.input_layernorm.weight",
        ))
        specs.append(build_direct_spec(
            resolver,
            f"layers.{layer_index}.mlp_norm.weight",
            f"{base}.post_attention_layernorm.weight",
        ))
        specs.append(build_direct_spec(
            resolver,
            f"layers.{layer_index}.mlp.gate_proj",
            f"{base}.mlp.gate_proj.weight",
        ))
        specs.append(build_direct_spec(
            resolver,
            f"layers.{layer_index}.mlp.up_proj",
            f"{base}.mlp.up_proj.weight",
        ))
        specs.append(build_direct_spec(
            resolver,
            f"layers.{layer_index}.mlp.down_proj",
            f"{base}.mlp.down_proj.weight",
        ))

        if layer_types[layer_index] == 1:
            specs.append(build_transformed_spec(
                resolver,
                f"layers.{layer_index}.full.q_proj",
                f"{base}.self_attn.q_proj.weight",
                lambda array, config=config: reorder_full_attention_q_proj_rows(
                    array,
                    num_attention_heads=int(config["num_attention_heads"]),
                    head_dim=int(config["head_dim"]),
                ),
            ))
            specs.append(build_direct_spec(
                resolver,
                f"layers.{layer_index}.full.k_proj",
                f"{base}.self_attn.k_proj.weight",
            ))
            specs.append(build_direct_spec(
                resolver,
                f"layers.{layer_index}.full.v_proj",
                f"{base}.self_attn.v_proj.weight",
            ))
            specs.append(build_direct_spec(
                resolver,
                f"layers.{layer_index}.full.o_proj",
                f"{base}.self_attn.o_proj.weight",
            ))
            specs.append(build_direct_spec(
                resolver,
                f"layers.{layer_index}.full.q_norm.weight",
                f"{base}.self_attn.q_norm.weight",
            ))
            specs.append(build_direct_spec(
                resolver,
                f"layers.{layer_index}.full.k_norm.weight",
                f"{base}.self_attn.k_norm.weight",
            ))
            continue

        specs.append(build_concat_rows_spec(
            resolver,
            f"layers.{layer_index}.linear.in_proj_qkvz",
            [
                f"{base}.linear_attn.in_proj_qkv.weight",
                f"{base}.linear_attn.in_proj_z.weight",
            ],
        ))
        specs.append(build_concat_rows_spec(
            resolver,
            f"layers.{layer_index}.linear.in_proj_ba",
            [
                f"{base}.linear_attn.in_proj_b.weight",
                f"{base}.linear_attn.in_proj_a.weight",
            ],
        ))
        specs.append(build_conv1d_spec(
            resolver,
            f"layers.{layer_index}.linear.conv1d_weight",
            f"{base}.linear_attn.conv1d.weight",
        ))
        specs.append(build_direct_spec(
            resolver,
            f"layers.{layer_index}.linear.dt_bias",
            f"{base}.linear_attn.dt_bias",
        ))
        specs.append(build_direct_spec(
            resolver,
            f"layers.{layer_index}.linear.a_log",
            f"{base}.linear_attn.A_log",
        ))
        specs.append(build_direct_spec(
            resolver,
            f"layers.{layer_index}.linear.norm_weight",
            f"{base}.linear_attn.norm.weight",
        ))
        specs.append(build_direct_spec(
            resolver,
            f"layers.{layer_index}.linear.out_proj",
            f"{base}.linear_attn.out_proj.weight",
        ))

    return specs


def detect_weight_source(hf_dir: Path) -> str:
    if (hf_dir / "weights.json").exists():
        return "json"
    if (hf_dir / "model.safetensors.index.json").exists() or (hf_dir / "model.safetensors").exists():
        return "safetensors"
    if list(hf_dir.glob("model.safetensors-*.safetensors")):
        return "safetensors"
    raise FileNotFoundError(f"no supported weight source found under {hf_dir}")


def load_tensor_specs(hf_dir: Path, config: dict) -> list[TensorSpec]:
    source = detect_weight_source(hf_dir)
    if source == "json":
        weights = json.loads((hf_dir / "weights.json").read_text())
        return build_json_tensor_specs(config, weights)

    resolver = SafeTensorResolver(hf_dir)
    try:
        return build_hf_tensor_specs(config, resolver)
    except Exception:
        resolver.close()
        raise


def build_tensor_table_blob(tensor_specs: list[TensorSpec]) -> tuple[bytes, int]:
    entries = []
    data_offset = 0
    for spec in tensor_specs:
        shape = list(spec.shape)
        if len(shape) > 4:
            raise ValueError(f"rank > 4 not supported for {spec.name}")
        entries.append(
            struct.pack(
                "<64sII6Q",
                spec.name.encode("utf-8"),
                TENSOR_DTYPE_F32,
                len(shape),
                *(shape + [0] * (4 - len(shape))),
                data_offset,
                spec.data_size,
            )
        )
        data_offset += spec.data_size
    return b"".join(entries), data_offset


def write_padding(fp: BinaryIO, target_offset: int) -> None:
    current = fp.tell()
    if target_offset < current:
        raise ValueError("target offset moved backwards")
    if target_offset > current:
        fp.write(b"\0" * (target_offset - current))


def write_buffer(writer: BinaryIO, buffer: memoryview, chunk_bytes: int = 1 << 22) -> None:
    for offset in range(0, len(buffer), chunk_bytes):
        writer.write(buffer[offset:offset + chunk_bytes])


def decode_tensor_buffer(buffer: memoryview, dtype: str) -> np.ndarray:
    if dtype == "F32":
        return np.frombuffer(buffer, dtype="<f4")
    if dtype == "F16":
        return np.frombuffer(buffer, dtype="<f2").astype(np.float32)
    if dtype == "BF16":
        words = np.frombuffer(buffer, dtype="<u2")
        return (words.astype(np.uint32) << 16).view("<f4")
    raise ValueError(f"unsupported safetensors dtype: {dtype}")


def load_safetensors_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as fp:
        header_len = struct.unpack("<Q", fp.read(8))[0]
        header = json.loads(fp.read(header_len))
    return header, 8 + header_len


def write_pack_file(
    out_path: Path,
    config: dict,
    vocab: dict,
    tokenizer_cfg: dict,
    tensor_specs: list[TensorSpec],
    tokenizer_blob: bytes,
    chat_blob: bytes,
) -> None:
    metadata_blob = build_metadata_blob(config, vocab, tokenizer_cfg)
    tensor_table_blob, tensor_data_size = build_tensor_table_blob(tensor_specs)

    header_size = 32
    section_count = 5
    section_table_size = section_count * 24
    cursor = align_up(header_size + section_table_size, 64)

    metadata_offset = cursor
    cursor = align_up(cursor + len(metadata_blob), 64)
    tensor_table_offset = cursor
    cursor = align_up(cursor + len(tensor_table_blob), 64)
    tensor_data_offset = cursor
    cursor = align_up(cursor + tensor_data_size, 64)
    tokenizer_offset = cursor
    cursor = align_up(cursor + len(tokenizer_blob), 64)
    chat_offset = cursor

    sections = [
        (SECTION_METADATA, metadata_offset, len(metadata_blob)),
        (SECTION_TENSOR_TABLE, tensor_table_offset, len(tensor_table_blob)),
        (SECTION_TENSOR_DATA, tensor_data_offset, tensor_data_size),
        (SECTION_TOKENIZER, tokenizer_offset, len(tokenizer_blob)),
        (SECTION_CHAT_TEMPLATE, chat_offset, len(chat_blob)),
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fp:
        fp.write(struct.pack("<QQQQ", PACK_MAGIC, 1, len(tensor_specs), len(sections)))
        for kind, offset, size in sections:
            fp.write(struct.pack("<IIQQ", kind, 0, offset, size))

        write_padding(fp, metadata_offset)
        fp.write(metadata_blob)
        write_padding(fp, tensor_table_offset)
        fp.write(tensor_table_blob)
        write_padding(fp, tensor_data_offset)
        for spec in tensor_specs:
            start = fp.tell()
            spec.write_data(fp)
            written = fp.tell() - start
            if written != spec.data_size:
                raise ValueError(f"wrote {written} bytes for {spec.name}, expected {spec.data_size}")
        write_padding(fp, tokenizer_offset)
        fp.write(tokenizer_blob)
        write_padding(fp, chat_offset)
        fp.write(chat_blob)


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
        config = load_model_config(hf_dir)
        vocab = json.loads((hf_dir / "vocab.json").read_text())
        tokens, merges, tokenizer_cfg = load_tokenizer_assets(hf_dir)
        tensor_specs = load_tensor_specs(hf_dir, config)
        write_pack_file(
            Path(args.out),
            config,
            vocab,
            tokenizer_cfg,
            tensor_specs,
            build_tokenizer_blob(tokens, merges, tokenizer_cfg),
            build_chat_template_blob(tokenizer_cfg),
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
