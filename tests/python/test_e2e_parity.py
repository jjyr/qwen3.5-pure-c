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


def test_e2e_parity_smoke(tmp_path):
    packed = tmp_path / "qwen35.qw35"
    pack = subprocess.run(
        [
            "python3",
            "tools/pack_model.py",
            "--hf-dir",
            "tests/fixtures/hf_tiny",
            "--out",
            str(packed),
            "--out-dir",
            str(tmp_path),
            "--text-only",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pack.returncode == 0
    assert main_for_test(str(packed), "hello", 1) == 0


def main_for_test(model: str, prompt: str, tokens: int) -> int:
    result = subprocess.run(
        [
            "./build/qw35_cli",
            "--model",
            model,
            "--prompt",
            prompt,
            "--max-new-tokens",
            str(tokens),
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
