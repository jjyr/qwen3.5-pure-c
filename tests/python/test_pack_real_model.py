import subprocess
from pathlib import Path


def test_pack_real_model_smoke(tmp_path):
    out = tmp_path / "qwen35.qw35"
    result = subprocess.run(
        [
            "python3",
            "tools/pack_model.py",
            "--hf-dir",
            "tests/fixtures/hf_tiny",
            "--out",
            str(out),
            "--out-dir",
            str(tmp_path),
            "--text-only",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert out.exists()
    assert Path(out).read_bytes()[:8] == (0x515733355041434B).to_bytes(8, "little")
