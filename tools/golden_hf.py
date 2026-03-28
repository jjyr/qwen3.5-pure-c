#!/usr/bin/env python3
import argparse
import json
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

LINEAR_ATTENTION_PREFILL_FIXTURE = """hidden_size 2
seq_len 2
num_key_heads 1
num_value_heads 1
key_head_dim 1
value_head_dim 1
conv_kernel_size 2
in_proj_qkvz 8 1 0 1 0 0 1 0 1
in_proj_ba 4 0 1 0 0
conv1d_weight 6 0 1 0 1 0 1
dt_bias 1 0
a_log 1 0
norm_weight 1 1
out_proj 2 1 0
input 4 1 1 1 2
expected_output 4 0.7310586 0 1.7615942 0
"""

LINEAR_ATTENTION_DECODE_FIXTURE = """hidden_size 2
seq_len 1
num_key_heads 1
num_value_heads 1
key_head_dim 1
value_head_dim 1
conv_kernel_size 2
in_proj_qkvz 8 1 0 1 0 0 1 0 1
in_proj_ba 4 0 1 0 0
conv1d_weight 6 0 1 0 1 0 1
dt_bias 1 0
a_log 1 0
norm_weight 1 1
out_proj 2 1 0
prefill_input 2 1 1
decode_input 2 1 2
expected_output 2 1.7615942 0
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
            "dump-linear-attention-prefill-case",
            "dump-linear-attention-decode-case",
            "dump-final-logits",
        ],
    )
    parser.add_argument("--hf-dir", help="Path to a local Hugging Face model directory.")
    parser.add_argument("--out-dir", help="Output directory for generated golden data.")
    parser.add_argument("--prompt", help="Prompt text for synthetic final-logits export.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.mode == "dump-full-attention-case" and args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "full_attention_case.bin").write_text(FULL_ATTENTION_FIXTURE, encoding="utf-8")
    if args.mode == "dump-linear-attention-prefill-case" and args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "linear_attention_prefill.bin").write_text(
            LINEAR_ATTENTION_PREFILL_FIXTURE,
            encoding="utf-8",
        )
    if args.mode == "dump-linear-attention-decode-case" and args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "linear_attention_decode.bin").write_text(
            LINEAR_ATTENTION_DECODE_FIXTURE,
            encoding="utf-8",
        )
    if args.mode == "dump-final-logits" and args.hf_dir and args.out_dir and args.prompt:
        hf_dir = Path(args.hf_dir)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        vocab = json.loads((hf_dir / "vocab.json").read_text())
        weights = json.loads((hf_dir / "weights.json").read_text())
        token_id = vocab.get(args.prompt, 0)
        hidden_size = len(weights["embedding"]) // len(vocab)
        embedding = weights["embedding"][token_id * hidden_size:(token_id + 1) * hidden_size]
        logits = []
        for row in range(len(vocab)):
            start = row * hidden_size
            lm_row = weights["lm_head"][start:start + hidden_size]
            logits.append(sum(a * b for a, b in zip(lm_row, embedding)))
        (out_dir / "final_logits.json").write_text(json.dumps({"prompt": args.prompt, "logits": logits}, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
