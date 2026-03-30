import json
import importlib.util
from pathlib import Path
import subprocess


def test_benchmark_standard_help_and_list():
    help_result = subprocess.run(
        ["python3", "tools/benchmark_standard.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_result.returncode == 0
    assert "list" in help_result.stdout
    assert "run" in help_result.stdout
    assert "compare" in help_result.stdout

    list_result = subprocess.run(
        ["python3", "tools/benchmark_standard.py", "list"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert list_result.returncode == 0
    assert "tiny-ref-pp16" in list_result.stdout
    assert "real-2b-pp512-accelerate" in list_result.stdout
    assert "gemm-nt-1x1536x1536-accelerate" in list_result.stdout


def test_benchmark_standard_run_persists_json(tmp_path):
    result = subprocess.run(
        [
            "python3",
            "tools/benchmark_standard.py",
            "run",
            "--scenario",
            "tiny-ref-pp16",
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    run_files = sorted(tmp_path.glob("*.json"))
    assert len(run_files) == 1
    data = json.loads(run_files[0].read_text(encoding="utf-8"))
    assert data["results"][0]["scenario"]["name"] == "tiny-ref-pp16"
    assert data["results"][0]["metrics"]["prefill_tok_s_avg"] >= 0.0
    assert "machine" in data
    assert "git" in data


def test_benchmark_standard_defaults_live_outside_build():
    module_path = Path("tools/benchmark_standard.py")
    spec = importlib.util.spec_from_file_location("benchmark_standard", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    expected_root = Path(".cache/qw35")
    assert module.DEFAULT_RUN_DIR == module.REPO_ROOT / expected_root / "benchmarks" / "runs"
    assert module.DEFAULT_BASELINE_DIR == module.REPO_ROOT / expected_root / "benchmarks" / "baselines"


def test_real_scenarios_use_repo_cache_model_path():
    scenarios = json.loads(Path("benchmarks/scenarios.json").read_text(encoding="utf-8"))
    real_scenarios = [
        scenario
        for scenario in scenarios["scenarios"]
        if scenario["model_requirement"] == "packed_real_2b"
    ]
    assert real_scenarios
    for scenario in real_scenarios:
        args = scenario["args"]
        model_index = args.index("--model") + 1
        assert args[model_index] == ".cache/qw35/model-cache/Qwen3.5-2B-text.qw35"


def test_benchmark_standard_compare_detects_regression(tmp_path):
    baseline = tmp_path / "baseline.json"
    current = tmp_path / "current.json"
    baseline.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "scenario": {
                            "name": "tiny-ref-pp16",
                            "regression_metrics": [
                                {
                                    "name": "prefill_tok_s_avg",
                                    "direction": "higher",
                                    "max_regression_pct": 5.0,
                                }
                            ],
                        },
                        "metrics": {"prefill_tok_s_avg": 100.0},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    current.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "scenario": {
                            "name": "tiny-ref-pp16",
                            "regression_metrics": [
                                {
                                    "name": "prefill_tok_s_avg",
                                    "direction": "higher",
                                    "max_regression_pct": 5.0,
                                }
                            ],
                        },
                        "metrics": {"prefill_tok_s_avg": 90.0},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            "python3",
            "tools/benchmark_standard.py",
            "compare",
            "--baseline",
            str(baseline),
            "--current",
            str(current),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "REGRESSION" in result.stdout
