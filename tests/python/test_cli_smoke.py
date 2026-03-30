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
    assert "--interactive" in result.stdout
    assert "--stats" in result.stdout
    assert "--profile" in result.stdout


def test_cli_help_mentions_prefill_and_decode_backend_flags():
    result = subprocess.run(
        ["./build/qw35_cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--prefill-backend" in result.stdout
    assert "--decode-backend" in result.stdout


def test_cli_help_mentions_kv_cache_type_flags():
    result = subprocess.run(
        ["./build/qw35_cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--kv-type-k" in result.stdout
    assert "--kv-type-v" in result.stdout
    assert "-ctk" in result.stdout
    assert "-ctv" in result.stdout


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


def test_cli_interactive_plain_mode_reports_stats():
    result = subprocess.run(
        [
            "./build/qw35_cli",
            "--interactive",
            "--stats",
            "--model",
            "tests/fixtures/tiny_model.qw35",
            "--max-new-tokens",
            "1",
        ],
        input="hello\n/exit\n",
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "2"
    assert "prompt_tokens=" in result.stderr
    assert "generated_tokens=" in result.stderr
    assert "prefill_tok_s=" in result.stderr
    assert "decode_tok_s=" in result.stderr


def test_cli_profile_reports_phase_breakdown():
    result = subprocess.run(
        [
            "./build/qw35_cli",
            "--profile",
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
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "2"
    assert "profile[prefill]" in result.stderr
    assert "profile[decode]" in result.stderr
    assert "runtime.lm_head" in result.stderr


def test_cli_accepts_bf16_f16_kv_cache_types(tmp_path):
    prompt_ids = tmp_path / "prompt_ids.txt"
    prompt_ids.write_text("1\n", encoding="utf-8")
    result = subprocess.run(
        [
            "./build/qw35_cli",
            "--model",
            "tests/fixtures/tiny_model.qw35",
            "--prompt-ids-file",
            str(prompt_ids),
            "--kv-type-k",
            "bf16",
            "--kv-type-v",
            "f16",
            "--max-new-tokens",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "2"


def test_make_chat_cli_runs_interactive_c_chat():
    result = subprocess.run(
        [
            "make",
            "chat-cli",
            "CHAT_CLI_MODEL=tests/fixtures/tiny_model.qw35",
            "CHAT_CLI_PREFILL_BACKEND=ref",
            "CHAT_CLI_DECODE_BACKEND=ref",
            "CHAT_CLI_THREADS=1",
            "CHAT_CLI_MAX_NEW_TOKENS=1",
        ],
        input="hello\n/exit\n",
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "prompt_tokens=" in result.stderr
    assert "generated_tokens=" in result.stderr
