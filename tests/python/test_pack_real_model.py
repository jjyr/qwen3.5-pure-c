import subprocess
from pathlib import Path
import struct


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
    raw = Path(out).read_bytes()
    magic, version, tensor_count, section_count = struct.unpack_from("<QQQQ", raw, 0)
    assert magic == 0x515733355041434B
    assert version == 1
    assert tensor_count >= 2
    assert section_count >= 4
    kinds = [
        struct.unpack_from("<I", raw, 32 + i * 24)[0]
        for i in range(section_count)
    ]
    assert 1 in kinds
    assert 2 in kinds
    assert 3 in kinds
    assert 4 in kinds
