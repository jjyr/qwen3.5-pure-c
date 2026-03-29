import os
from pathlib import Path
import subprocess

import pytest


MODEL_DIR = Path("/Users/jjy/Models/Qwen3.5-2B")


def require_real_model() -> None:
    if os.environ.get("QW35_RUN_REAL_2B") != "1":
        pytest.skip("set QW35_RUN_REAL_2B=1 to run the real 2B importer test")
    if not MODEL_DIR.exists():
        pytest.skip(f"missing local model directory: {MODEL_DIR}")


def test_import_and_run_real_qwen35_2b(tmp_path):
    require_real_model()

    packed = tmp_path / "Qwen3.5-2B-text.qw35"
    pack = subprocess.run(
        [
            "python3",
            "tools/pack_model.py",
            "--hf-dir",
            str(MODEL_DIR),
            "--out",
            str(packed),
            "--out-dir",
            str(tmp_path / "artifacts"),
            "--text-only",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pack.returncode == 0, pack.stderr
    assert packed.exists()

    run = subprocess.run(
        [
            "./build/qw35_cli",
            "--model",
            str(packed),
            "--prompt",
            "hello",
            "--max-new-tokens",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip()
