import subprocess


def test_bench_help():
    result = subprocess.run(
        ["./build/qw35_bench", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--model" in result.stdout
    assert "--runs" in result.stdout
    assert "--warmup" in result.stdout


def test_bench_runs_on_tiny_fixture():
    result = subprocess.run(
        [
            "./build/qw35_bench",
            "--backend",
            "ref",
            "--model",
            "tests/fixtures/tiny_model.qw35",
            "--prompt",
            "hello",
            "--max-new-tokens",
            "1",
            "--runs",
            "2",
            "--warmup",
            "0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "bench:" in result.stdout
    assert "summary:" in result.stdout
    assert "prefill_tok_s_avg=" in result.stdout
    assert "decode_tok_s_avg=" in result.stdout
