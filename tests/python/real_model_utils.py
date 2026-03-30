import os
from pathlib import Path
import subprocess

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path("/Users/jjy/Models/Qwen3.5-2B")
PACKED_MODEL = REPO_ROOT / ".cache" / "qw35" / "model-cache" / "Qwen3.5-2B-text.qw35"
MIN_PACK_BYTES = 1_000_000_000


def require_real_model() -> None:
    if os.environ.get("QW35_RUN_REAL_2B") != "1":
        pytest.skip("set QW35_RUN_REAL_2B=1 to run the real 2B tests")
    if not MODEL_DIR.exists():
        pytest.skip(f"missing local model directory: {MODEL_DIR}")


def ensure_packed_real_model() -> Path:
    require_real_model()

    if PACKED_MODEL.exists() and PACKED_MODEL.stat().st_size >= MIN_PACK_BYTES:
        return PACKED_MODEL

    PACKED_MODEL.parent.mkdir(parents=True, exist_ok=True)
    pack = subprocess.run(
        [
            "python3",
            "tools/pack_model.py",
            "--hf-dir",
            str(MODEL_DIR),
            "--out",
            str(PACKED_MODEL),
            "--text-only",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert pack.returncode == 0, pack.stderr
    assert PACKED_MODEL.exists()
    assert PACKED_MODEL.stat().st_size >= MIN_PACK_BYTES
    return PACKED_MODEL
