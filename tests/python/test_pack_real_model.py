import subprocess
from pathlib import Path
import struct
import json

import numpy as np

import tools.pack_model as pack_model


def test_legacy_qw35tiny1_format_rejected(tmp_path):
    legacy = tmp_path / "legacy_tiny.qw35"
    legacy.write_text(
        "\n".join(
            [
                "QW35TINY1",
                "vocab_size 4",
                "hidden_size 2",
                "embedding 8 0 0 1 0 0 1 1 1",
                "lm_head 8 0 0 0 0 2 0 0 1",
                "token 0\t<unk>",
                "token 1\thello",
                "token 2\tworld",
                "token 3\t!",
                "",
            ]
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            "./build/qw35_cli",
            "--model",
            str(legacy),
            "--prompt",
            "hello",
            "--max-new-tokens",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0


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


def test_tied_embedding_pack_runs_without_lm_head(tmp_path):
    hf_dir = tmp_path / "hf_tied"
    hf_dir.mkdir()

    config = json.loads(Path("tests/fixtures/hf_tiny/config.json").read_text())
    vocab = json.loads(Path("tests/fixtures/hf_tiny/vocab.json").read_text())
    tokenizer_config = json.loads(Path("tests/fixtures/hf_tiny/tokenizer_config.json").read_text())
    weights = json.loads(Path("tests/fixtures/hf_tiny/weights.json").read_text())
    weights.pop("lm_head")

    (hf_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (hf_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (hf_dir / "tokenizer_config.json").write_text(json.dumps(tokenizer_config), encoding="utf-8")
    (hf_dir / "weights.json").write_text(json.dumps(weights), encoding="utf-8")
    (hf_dir / "merges.txt").write_text(Path("tests/fixtures/hf_tiny/merges.txt").read_text(), encoding="utf-8")

    packed = tmp_path / "tied.qw35"
    pack = subprocess.run(
        [
            "python3",
            "tools/pack_model.py",
            "--hf-dir",
            str(hf_dir),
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
    assert run.stdout.strip() == "1"


def test_reorder_full_attention_q_proj_rows_matches_runtime_layout():
    rows = np.arange(12, dtype=np.float32).reshape(12, 1)

    reordered = pack_model.reorder_full_attention_q_proj_rows(
        rows,
        num_attention_heads=2,
        head_dim=3,
    )

    expected = np.asarray([0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11], dtype=np.float32).reshape(12, 1)
    np.testing.assert_array_equal(reordered, expected)


def test_normalize_config_preserves_rope_theta_from_rope_parameters():
    config = pack_model.normalize_config(
        {
            "text_config": {
                "hidden_size": 8,
                "rope_parameters": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                },
            }
        }
    )

    assert config["partial_rotary_factor"] == 0.25
    assert config["rope_theta"] == 10000000
