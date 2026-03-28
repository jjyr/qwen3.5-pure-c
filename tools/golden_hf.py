#!/usr/bin/env python3
import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Emit Hugging Face golden references for qw35.")
    parser.add_argument("mode", nargs="?", choices=["dump-config", "dump-tokenizer-meta"])
    parser.add_argument("--hf-dir", help="Path to a local Hugging Face model directory.")
    parser.add_argument("--out-dir", help="Output directory for generated golden data.")
    return parser


def main() -> int:
    parser = build_parser()
    parser.parse_args()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
