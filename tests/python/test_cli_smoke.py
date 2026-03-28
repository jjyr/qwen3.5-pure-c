import subprocess


def test_cli_help():
    result = subprocess.run(
        ["./build/qw35_cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--model" in result.stdout
