#!/usr/bin/env python3
import argparse
import subprocess


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--tokens", type=int, default=1)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = subprocess.run(
        [
            "./build/qw35_cli",
            "--model",
            args.model,
            "--prompt",
            args.prompt,
            "--max-new-tokens",
            str(args.tokens),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return result.returncode
    return 0 if result.stdout.strip().splitlines()[:1] == ["2"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
