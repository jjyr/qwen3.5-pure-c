import subprocess

from real_model_utils import ensure_packed_real_model, require_real_model


def test_import_and_run_real_qwen35_2b():
    require_real_model()
    packed = ensure_packed_real_model()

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
