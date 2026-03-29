#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tokenizers import Tokenizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a full chat-style prompt through qw35_cli.")
    parser.add_argument("--model", required=True, help="Path to a packed .qw35 model.")
    parser.add_argument("--hf-dir", required=True, help="Path to the source HF model directory with tokenizer.json.")
    parser.add_argument("--prompt", required=True, help="User question.")
    parser.add_argument("--system", default="You are a helpful assistant.", help="Optional system prompt.")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Maximum number of generated tokens.")
    parser.add_argument("--backend", default="ref", help="Backend to pass through to qw35_cli.")
    return parser


def build_qwen_chat_prompt(system: str, prompt: str) -> str:
    parts = []
    if system:
        parts.append(f"<|im_start|>system\n{system}<|im_end|>")
    parts.append(f"<|im_start|>user\n{prompt}<|im_end|>")
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "\n".join(parts)


def collect_generated_ids(stdout: str, stop_token_ids: set[int]) -> list[int]:
    generated_ids: list[int] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        token_id = int(line)
        if token_id in stop_token_ids:
            break
        generated_ids.append(token_id)
    return generated_ids


def trim_chat_completion(text: str, prompt: str) -> str:
    echo_marker = f"\nuser\n{prompt}\nassistant\n<think>\n\n</think>\n\n"
    idx = text.find(echo_marker)
    if idx >= 0:
        text = text[:idx]
    return text.strip()


def main() -> int:
    args = build_parser().parse_args()

    tokenizer = Tokenizer.from_file(str(Path(args.hf_dir) / "tokenizer.json"))
    prompt_text = build_qwen_chat_prompt(args.system, args.prompt)
    encoding = tokenizer.encode(prompt_text)

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as fp:
        ids_path = Path(fp.name)
        for token_id in encoding.ids:
            fp.write(f"{token_id}\n")

    try:
        result = subprocess.run(
            [
                "./build/qw35_cli",
                "--model",
                args.model,
                "--prompt-ids-file",
                str(ids_path),
                "--backend",
                args.backend,
                "--max-new-tokens",
                str(args.max_new_tokens),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            sys.stderr.write(result.stderr)
            return result.returncode

        stop_token_ids = {
            token_id
            for token_id in (
                tokenizer.token_to_id("<|im_start|>"),
                tokenizer.token_to_id("<|im_end|>"),
            )
            if token_id is not None
        }
        generated_ids = collect_generated_ids(result.stdout, stop_token_ids)

        text = trim_chat_completion(
            tokenizer.decode(generated_ids, skip_special_tokens=True),
            prompt=args.prompt,
        )
        sys.stdout.write(text)
        if text and not text.endswith("\n"):
            sys.stdout.write("\n")
        return 0
    finally:
        try:
            os.unlink(ids_path)
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
