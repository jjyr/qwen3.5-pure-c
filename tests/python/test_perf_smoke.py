import subprocess
import sys


def test_cli_runs_with_accelerate_backend():
    result = subprocess.run(
        [
            "./build/qw35_cli",
            "--backend",
            "accelerate",
            "--model",
            "tests/fixtures/tiny_model.qw35",
            "--prompt",
            "hello",
            "--max-new-tokens",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "2"


def test_cli_runs_with_metal_backend():
    if sys.platform != "darwin":
        return

    result = subprocess.run(
        [
            "./build/qw35_cli",
            "--backend",
            "metal",
            "--model",
            "tests/fixtures/tiny_model.qw35",
            "--prompt",
            "hello",
            "--max-new-tokens",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 and result.stderr.strip() == "metal backend unavailable":
        return
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "2"


def test_cli_runs_with_metal_prefill_and_accelerate_decode():
    if sys.platform != "darwin":
        return

    result = subprocess.run(
        [
            "./build/qw35_cli",
            "--prefill-backend",
            "metal",
            "--decode-backend",
            "accelerate",
            "--model",
            "tests/fixtures/tiny_model.qw35",
            "--prompt",
            "hello",
            "--max-new-tokens",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 and result.stderr.strip() == "metal backend unavailable":
        return
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "2"
