#!/usr/bin/env python3
import argparse
import json
import struct
from pathlib import Path
from typing import Optional


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pack Qwen3.5 assets into qw35 format.")
    parser.add_argument("--hf-dir", help="Path to a local Hugging Face model directory.")
    parser.add_argument("--out", help="Output qw35 pack path.")
    parser.add_argument("--out-dir", help="Output directory for generated artifacts.")
    parser.add_argument("--chat-meta-out", help="Optional JSON file for flattened chat metadata.")
    parser.add_argument("--text-only", action="store_true", help="Export only text model assets.")
    return parser


def export_tokenizer(hf_dir: Path, out_dir: Path, chat_meta_out: Optional[Path] = None) -> None:
    vocab_path = hf_dir / "vocab.json"
    merges_path = hf_dir / "merges.txt"
    tokenizer_cfg_path = hf_dir / "tokenizer_config.json"

    if not vocab_path.exists():
        return

    vocab = json.loads(vocab_path.read_text())
    inverse_vocab = [""] * (max(vocab.values()) + 1)
    for token, idx in vocab.items():
        inverse_vocab[idx] = token

    merges = []
    if merges_path.exists():
        merges = [
            line.strip()
            for line in merges_path.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]

    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.qw35tok"
    with tok_path.open("w", encoding="utf-8") as fp:
        fp.write("QW35TOK1\n")
        fp.write(f"vocab_size {len(inverse_vocab)}\n")
        fp.write(f"merge_count {len(merges)}\n")
        for idx, token in enumerate(inverse_vocab):
            fp.write(f"{idx}\t{token}\n")

    if tokenizer_cfg_path.exists():
        cfg = json.loads(tokenizer_cfg_path.read_text())
        meta = {
            "special_tokens_map": cfg.get("added_tokens_decoder", {}),
            "chat_template": cfg.get("chat_template", ""),
            "eos_token": cfg.get("eos_token"),
            "add_generation_prompt": True,
        }
        meta_path = chat_meta_out or (out_dir / "tokenizer_meta.json")
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.hf_dir and args.out_dir:
        export_tokenizer(
            Path(args.hf_dir),
            Path(args.out_dir),
            Path(args.chat_meta_out) if args.chat_meta_out else None,
        )
    if args.hf_dir and args.out:
        hf_dir = Path(args.hf_dir)
        config = json.loads((hf_dir / "config.json").read_text())
        weights = json.loads((hf_dir / "weights.json").read_text())
        vocab = json.loads((hf_dir / "vocab.json").read_text())
        inverse_vocab = [""] * config["vocab_size"]
        for token, idx in vocab.items():
            inverse_vocab[idx] = token

        lines = [
            "QW35TINY1",
            f"vocab_size {config['vocab_size']}",
            f"hidden_size {config['hidden_size']}",
            "embedding {} {}".format(
                len(weights["embedding"]),
                " ".join(str(x) for x in weights["embedding"]),
            ),
            "lm_head {} {}".format(
                len(weights["lm_head"]),
                " ".join(str(x) for x in weights["lm_head"]),
            ),
        ]
        for idx, token in enumerate(inverse_vocab):
            lines.append(f"token {idx}\t{token}")

        payload = ("\n".join(lines) + "\n").encode("utf-8")
        header = struct.pack("<QQQQ", 0x515733355041434B, 1, 0, 1)
        Path(args.out).write_bytes(header + payload)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
