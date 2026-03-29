import subprocess

import tools.chat as chat_tool
from real_model_utils import MODEL_DIR, ensure_packed_real_model, require_real_model


def test_chat_wrapper_runs_real_question():
    require_real_model()
    packed = ensure_packed_real_model()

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


def test_pure_c_chat_cli_runs_real_question():
    require_real_model()
    packed = ensure_packed_real_model()

    chat = subprocess.run(
        [
            "./build/qw35_cli",
            "--chat",
            "--model",
            str(packed),
            "--prompt",
            "What is 2 plus 2?",
            "--max-new-tokens",
            "32",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chat.returncode == 0, chat.stderr
    assert chat.stdout.strip() == "2 plus 2 equals **4**."


def test_pure_c_interactive_chat_cli_reports_stats():
    require_real_model()
    packed = ensure_packed_real_model()

    chat = subprocess.run(
        [
            "./build/qw35_cli",
            "--chat",
            "--interactive",
            "--stats",
            "--model",
            str(packed),
            "--max-new-tokens",
            "32",
        ],
        input="What is 2 plus 2?\n/exit\n",
        capture_output=True,
        text=True,
        check=False,
    )
    assert chat.returncode == 0, chat.stderr
    assert chat.stdout.strip() == "2 plus 2 equals **4**."
    assert "prompt_tokens=" in chat.stderr
    assert "generated_tokens=" in chat.stderr
    assert "prefill_tok_s=" in chat.stderr
    assert "decode_tok_s=" in chat.stderr


def test_pure_c_interactive_chat_cli_handles_two_turns():
    require_real_model()
    packed = ensure_packed_real_model()

    chat = subprocess.run(
        [
            "./build/qw35_cli",
            "--chat",
            "--interactive",
            "--stats",
            "--model",
            str(packed),
            "--max-new-tokens",
            "32",
        ],
        input="What is 2 plus 2?\n北京是中国的首都吗？请简短回答。\n/exit\n",
        capture_output=True,
        text=True,
        check=False,
    )
    assert chat.returncode == 0, chat.stderr
    assert chat.stdout.splitlines() == [
        "2 plus 2 equals **4**.",
        "是的，北京是中国的首都。",
    ]
    assert chat.stderr.count("prompt_tokens=") == 2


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


def test_trim_chat_completion_keeps_different_follow_up_prompt():
    text = (
        "This answer mentions a transcript shape.\n"
        "user\n"
        "What is 3 plus 3?\n"
        "assistant\n"
        "<think>\n\n"
        "</think>\n\n"
        "But it is still part of the answer."
    )

    assert chat_tool.trim_chat_completion(text, prompt="What is 2 plus 2?") == text
