from pathlib import Path
import subprocess


def test_pack_model_has_help():
    result = subprocess.run(
        ["python3", "tools/pack_model.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--hf-dir" in result.stdout


def test_golden_hf_has_help():
    result = subprocess.run(
        ["python3", "tools/golden_hf.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--out-dir" in result.stdout


def test_benchmark_standard_has_help():
    result = subprocess.run(
        ["python3", "tools/benchmark_standard.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "compare" in result.stdout
    assert "baseline" in result.stdout
