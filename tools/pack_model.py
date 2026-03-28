#!/usr/bin/env python3
import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pack Qwen3.5 assets into qw35 format.")
    parser.add_argument("--hf-dir", help="Path to a local Hugging Face model directory.")
    parser.add_argument("--out", help="Output qw35 pack path.")
    parser.add_argument("--out-dir", help="Output directory for generated artifacts.")
    parser.add_argument("--text-only", action="store_true", help="Export only text model assets.")
    return parser


def main() -> int:
    parser = build_parser()
    parser.parse_args()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
