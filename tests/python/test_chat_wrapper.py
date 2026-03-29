import os
from pathlib import Path
import subprocess

import pytest

import tools.chat as chat_tool


MODEL_DIR = Path("/Users/jjy/Models/Qwen3.5-2B")


def require_real_model() -> None:
    if os.environ.get("QW35_RUN_REAL_2B") != "1":
        pytest.skip("set QW35_RUN_REAL_2B=1 to run the real 2B chat test")
    if not MODEL_DIR.exists():
        pytest.skip(f"missing local model directory: {MODEL_DIR}")


def test_chat_wrapper_runs_real_question(tmp_path):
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

    chat = subprocess.run(
        [
            "python3",
            "tools/chat.py",
            "--model",
            str(packed),
            "--hf-dir",
            str(MODEL_DIR),
            "--prompt",
            "What is 2 plus 2?",
            "--max-new-tokens",
            "8",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chat.returncode == 0, chat.stderr
    assert chat.stdout.strip() == "2 plus 2 equals **4**."


def test_build_qwen_chat_prompt_matches_qwen35_template_shape():
    prompt = chat_tool.build_qwen_chat_prompt(
        "You are a helpful assistant.",
        "What is 2 plus 2?",
    )

    assert prompt == (
        "<|im_start|>system\n"
        "You are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n"
        "What is 2 plus 2?<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n\n"
        "</think>\n\n"
    )


def test_collect_generated_ids_stops_at_special_token():
    ids = chat_tool.collect_generated_ids(
        "11\n12\n151644\n13\n",
        stop_token_ids={151644},
    )

    assert ids == [11, 12]


def test_trim_chat_completion_removes_follow_up_turn_echo():
    trimmed = chat_tool.trim_chat_completion(
        "2 plus 2 equals **4**.\n"
        "user\n"
        "What is 2 plus 2?\n"
        "assistant\n"
        "<think>\n\n"
        "</think>\n\n"
        "2",
        prompt="What is 2 plus 2?",
    )

    assert trimmed == "2 plus 2 equals **4**."


def test_trim_chat_completion_keeps_unrelated_role_words():
    text = (
        "Use the following labels in your report:\n"
        "user\n"
        "assistant\n"
        "system"
    )

    assert chat_tool.trim_chat_completion(text, prompt="What is 2 plus 2?") == text
