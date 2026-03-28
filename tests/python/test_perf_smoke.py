import subprocess


def test_cli_runs_with_accelerate_backend():
    result = subprocess.run(
        ["./build/qw35_cli", "--backend", "accelerate", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
