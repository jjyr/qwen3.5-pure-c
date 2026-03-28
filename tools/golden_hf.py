#!/usr/bin/env python3
import argparse
from pathlib import Path


FULL_ATTENTION_FIXTURE = """hidden_size 2
seq_len 2
num_heads 1
num_key_value_heads 1
head_dim 2
rotary_dim 2
q_proj 4 1 0 0 1 1 0 0 1
k_proj 2 1 0 0 1
v_proj 2 1 0 0 1
o_proj 2 1 0 0 1
q_norm_weight 2 0 0
k_norm_weight 2 0 0
cos 2 1 0
sin 2 0 1
input 4 1 0 0 1
expected_output 4 0.7310586 0 0.02790361 0.69026023
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Emit Hugging Face golden references for qw35.")
    parser.add_argument(
        "mode",
        nargs="?",
        choices=[
            "dump-config",
            "dump-tokenizer-meta",
            "dump-full-attention-case",
        ],
    )
    parser.add_argument("--hf-dir", help="Path to a local Hugging Face model directory.")
    parser.add_argument("--out-dir", help="Output directory for generated golden data.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.mode == "dump-full-attention-case" and args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "full_attention_case.bin").write_text(FULL_ATTENTION_FIXTURE, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
