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


def test_cli_accepts_prompt_ids_file(tmp_path):
    prompt_ids = tmp_path / "prompt_ids.txt"
    prompt_ids.write_text("1\n", encoding="utf-8")
    result = subprocess.run(
        [
            "./build/qw35_cli",
            "--model",
            "tests/fixtures/tiny_model.qw35",
            "--prompt-ids-file",
            str(prompt_ids),
            "--max-new-tokens",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "2"
