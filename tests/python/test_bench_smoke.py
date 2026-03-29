import json
import subprocess
import sys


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
    assert "--profile" in result.stdout


def test_bench_help_mentions_release_and_profile_json():
    make_help = subprocess.run(
        ["make", "help"],
        capture_output=True,
        text=True,
        check=False,
    )
    bench_help = subprocess.run(
        ["./build/qw35_bench", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert make_help.returncode == 0
    assert "MODE=release|debug" in make_help.stdout
    assert bench_help.returncode == 0
    assert "--profile-json-out" in bench_help.stdout


def test_bench_help_mentions_prefill_and_decode_backend_flags():
    result = subprocess.run(
        ["./build/qw35_bench", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--prefill-backend" in result.stdout
    assert "--decode-backend" in result.stdout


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


def test_bench_phase_backend_overrides_apply_after_backend_shortcut():
    result = subprocess.run(
        [
            "./build/qw35_bench",
            "--prefill-backend",
            "ref",
            "--backend",
            "accelerate",
            "--model",
            "tests/fixtures/tiny_model.qw35",
            "--prompt",
            "hello",
            "--max-new-tokens",
            "0",
            "--runs",
            "1",
            "--warmup",
            "0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "bench: backend=mixed prefill_backend=ref decode_backend=accelerate" in result.stdout


def test_bench_profile_reports_phase_breakdown():
    result = subprocess.run(
        [
            "./build/qw35_bench",
            "--backend",
            "ref",
            "--profile",
            "--model",
            "tests/fixtures/tiny_model.qw35",
            "--prompt",
            "hello",
            "--max-new-tokens",
            "1",
            "--runs",
            "1",
            "--warmup",
            "0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "profile[prefill]" in result.stdout
    assert "profile[decode]" in result.stdout
    assert "backend.gemv" in result.stdout


def test_bench_profile_json_contains_prefill_and_decode(tmp_path):
    out_path = tmp_path / "profile.json"
    result = subprocess.run(
        [
            "./build/qw35_bench",
            "--decode-backend",
            "accelerate",
            "--backend",
            "ref",
            "--profile",
            "--profile-json-out",
            str(out_path),
            "--model",
            "tests/fixtures/tiny_model.qw35",
            "--prompt",
            "hello",
            "--max-new-tokens",
            "1",
            "--runs",
            "1",
            "--warmup",
            "0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["selected_backend"] == "mixed"
    assert data["prefill_backend"] == "ref"
    assert data["decode_backend"] == "accelerate"
    assert "prefill" in data
    assert "decode" in data
    assert "runtime" in data["prefill"]
    assert "backend" in data["decode"]


def test_bench_runs_with_metal_backend_on_tiny_fixture():
    if sys.platform != "darwin":
        return

    result = subprocess.run(
        [
            "./build/qw35_bench",
            "--backend",
            "metal",
            "--model",
            "tests/fixtures/tiny_model.qw35",
            "--prompt",
            "hello",
            "--max-new-tokens",
            "1",
            "--runs",
            "1",
            "--warmup",
            "0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 and result.stderr.strip() == "metal backend unavailable":
        return
    assert result.returncode == 0, result.stderr
    assert "bench: backend=metal" in result.stdout
    assert "summary:" in result.stdout
