import subprocess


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
