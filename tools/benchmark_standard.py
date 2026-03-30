#!/usr/bin/env python3
import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


REPO_ROOT = Path(__file__).resolve().parents[1]
SCENARIO_PATH = REPO_ROOT / "benchmarks" / "scenarios.json"
DEFAULT_CACHE_DIR = REPO_ROOT / ".cache" / "qw35"
DEFAULT_RUN_DIR = DEFAULT_CACHE_DIR / "benchmarks" / "runs"
DEFAULT_BASELINE_DIR = DEFAULT_CACHE_DIR / "benchmarks" / "baselines"


@dataclass
class RegressionMetric:
    name: str
    direction: str
    max_regression_pct: float


@dataclass
class Scenario:
    name: str
    kind: str
    description: str
    tags: list[str]
    model_requirement: str
    binary: str
    args: list[str]
    regression_metrics: list[RegressionMetric]
    env: Optional[dict[str, str]] = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run fixed benchmark standards, persist JSON results, compare runs, "
            "and promote baselines."
        )
    )
    subparsers = parser.add_subparsers(dest="command")

    list_parser = subparsers.add_parser("list", help="List fixed benchmark scenarios.")
    list_parser.add_argument("--tag", action="append", default=[], help="Filter listed scenarios by tag.")

    run_parser = subparsers.add_parser("run", help="Run one or more scenarios and persist JSON results.")
    run_parser.add_argument("--scenario", action="append", default=[], help="Scenario name to run.")
    run_parser.add_argument("--tag", action="append", default=[], help="Run all scenarios matching a tag.")
    run_parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_RUN_DIR),
        help="Directory where run JSON artifacts are written.",
    )
    run_parser.add_argument(
        "--build-mode",
        default="unknown",
        help="Build mode label to record in the artifact, for example debug or release.",
    )
    run_parser.add_argument(
        "--model-path",
        help="Override the --model path for qw35_bench scenarios.",
    )
    run_parser.add_argument(
        "--baseline",
        help="Optional baseline JSON to compare against after the run completes.",
    )

    compare_parser = subparsers.add_parser("compare", help="Compare two persisted benchmark JSON artifacts.")
    compare_parser.add_argument("--baseline", required=True, help="Baseline JSON artifact.")
    compare_parser.add_argument("--current", required=True, help="Current JSON artifact.")

    baseline_parser = subparsers.add_parser("baseline", help="Promote a persisted run artifact into baselines.")
    baseline_parser.add_argument("--run", required=True, help="Run JSON artifact to promote.")
    baseline_parser.add_argument("--name", required=True, help="Baseline file name without extension.")
    baseline_parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_BASELINE_DIR),
        help="Directory where promoted baselines are stored.",
    )

    return parser


def load_scenarios() -> list[Scenario]:
    raw = json.loads(SCENARIO_PATH.read_text(encoding="utf-8"))
    scenarios = []
    for item in raw.get("scenarios", []):
        metrics = [
            RegressionMetric(
                name=metric["name"],
                direction=metric["direction"],
                max_regression_pct=float(metric["max_regression_pct"]),
            )
            for metric in item.get("regression_metrics", [])
        ]
        scenarios.append(
            Scenario(
                name=item["name"],
                kind=item["kind"],
                description=item["description"],
                tags=list(item.get("tags", [])),
                model_requirement=item.get("model_requirement", "none"),
                binary=item["binary"],
                args=list(item.get("args", [])),
                regression_metrics=metrics,
                env=dict(item.get("env", {})) if item.get("env") else None,
            )
        )
    return scenarios


def select_scenarios(
    scenarios: list[Scenario],
    names: list[str],
    tags: list[str],
) -> list[Scenario]:
    selected = []
    seen = set()
    for scenario in scenarios:
        name_match = bool(names) and scenario.name in names
        tag_match = bool(tags) and any(tag in scenario.tags for tag in tags)
        if not names and not tags:
            tag_match = "standard" in scenario.tags
        if name_match or tag_match:
            if scenario.name not in seen:
                selected.append(scenario)
                seen.add(scenario.name)

    if names:
        missing = [name for name in names if name not in seen]
        if missing:
            raise ValueError(f"unknown scenario(s): {', '.join(missing)}")
    if not selected:
        raise ValueError("no scenarios selected")
    return selected


def override_model_arg(args: list[str], model_path: str) -> list[str]:
    updated = list(args)
    for index, value in enumerate(updated):
        if value == "--model" and index + 1 < len(updated):
            updated[index + 1] = model_path
            return updated
    updated.extend(["--model", model_path])
    return updated


def collect_machine_info() -> dict[str, Any]:
    return {
        "hostname": socket.gethostname(),
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
    }


def run_git_command(args: list[str]) -> Optional[str]:
    result = subprocess.run(
        ["git"] + args,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def collect_git_info() -> dict[str, Any]:
    return {
        "commit": run_git_command(["rev-parse", "HEAD"]),
        "branch": run_git_command(["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(run_git_command(["status", "--short"])),
    }


def parse_key_value_token(token: str) -> tuple[str, Any]:
    key, value = token.split("=", 1)
    try:
        if "." in value:
            return key, float(value)
        return key, int(value)
    except ValueError:
        return key, value


def parse_qw35_bench_metrics(stdout: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    in_summary = False
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "summary:":
            in_summary = True
            continue
        if not in_summary:
            continue
        for token in line.split():
            if "=" not in token:
                continue
            key, value = parse_key_value_token(token)
            metrics[key] = value
    if not metrics:
        raise ValueError("failed to parse qw35_bench summary metrics")
    return metrics


def parse_gemm_metrics(stdout: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for token in stdout.split():
        if "=" not in token:
            continue
        key, value = parse_key_value_token(token)
        metrics[key] = value
    if not metrics:
        raise ValueError("failed to parse bench_gemm_nt metrics")
    return metrics


def parse_metrics(kind: str, stdout: str) -> dict[str, Any]:
    if kind == "qw35_bench":
        return parse_qw35_bench_metrics(stdout)
    if kind == "bench_gemm_nt":
        return parse_gemm_metrics(stdout)
    raise ValueError(f"unsupported scenario kind: {kind}")


def scenario_to_json(scenario: Scenario) -> dict[str, Any]:
    data = asdict(scenario)
    return data


def run_scenario(scenario: Scenario, build_mode: str, model_path: Optional[str]) -> dict[str, Any]:
    binary_path = REPO_ROOT / scenario.binary
    if not binary_path.exists():
        raise FileNotFoundError(f"missing benchmark binary: {binary_path}")

    scenario_args = list(scenario.args)
    if model_path and scenario.kind == "qw35_bench":
        scenario_args = override_model_arg(scenario_args, model_path)

    command = [str(binary_path)] + scenario_args
    env = dict(scenario.env or {})
    proc_env = dict(os.environ)
    proc_env.update(env)

    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=proc_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"scenario {scenario.name} failed with code {result.returncode}: {result.stderr.strip()}"
        )

    return {
        "scenario": scenario_to_json(scenario),
        "status": "ok",
        "build_mode": build_mode,
        "command": command,
        "env": env,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "metrics": parse_metrics(scenario.kind, result.stdout),
    }


def write_run_bundle(bundle: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = bundle["created_at"].replace(":", "").replace("-", "").replace("+00:00", "Z")
    path = output_dir / f"{timestamp}.json"
    path.write_text(json.dumps(bundle, indent=2, sort_keys=True), encoding="utf-8")
    return path


def load_bundle(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def compare_metric(metric: RegressionMetric, baseline_value: Any, current_value: Any) -> tuple[bool, float]:
    baseline_number = float(baseline_value)
    current_number = float(current_value)
    if baseline_number == 0.0:
        delta_pct = 0.0 if current_number == 0.0 else 100.0
    else:
        delta_pct = ((current_number - baseline_number) / baseline_number) * 100.0

    if metric.direction == "higher":
        is_regression = current_number < baseline_number * (1.0 - metric.max_regression_pct / 100.0)
    elif metric.direction == "lower":
        is_regression = current_number > baseline_number * (1.0 + metric.max_regression_pct / 100.0)
    else:
        raise ValueError(f"unsupported metric direction: {metric.direction}")
    return is_regression, delta_pct


def compare_bundles(baseline: dict[str, Any], current: dict[str, Any]) -> int:
    baseline_results = {
        item["scenario"]["name"]: item
        for item in baseline.get("results", [])
    }
    current_results = {
        item["scenario"]["name"]: item
        for item in current.get("results", [])
    }

    failures = 0
    for scenario_name, baseline_result in baseline_results.items():
        if scenario_name not in current_results:
            print(f"REGRESSION {scenario_name} missing from current results")
            failures += 1
            continue
        current_result = current_results[scenario_name]
        metric_defs = current_result["scenario"].get("regression_metrics") or baseline_result["scenario"].get(
            "regression_metrics",
            [],
        )
        for raw_metric in metric_defs:
            metric = RegressionMetric(
                name=raw_metric["name"],
                direction=raw_metric["direction"],
                max_regression_pct=float(raw_metric["max_regression_pct"]),
            )
            if metric.name not in baseline_result["metrics"] or metric.name not in current_result["metrics"]:
                print(f"REGRESSION {scenario_name} missing metric {metric.name}")
                failures += 1
                continue
            is_regression, delta_pct = compare_metric(
                metric,
                baseline_result["metrics"][metric.name],
                current_result["metrics"][metric.name],
            )
            status = "REGRESSION" if is_regression else "OK"
            print(
                f"{status} {scenario_name} {metric.name} "
                f"baseline={baseline_result['metrics'][metric.name]} "
                f"current={current_result['metrics'][metric.name]} "
                f"delta_pct={delta_pct:.2f} "
                f"threshold_pct={metric.max_regression_pct:.2f}"
            )
            if is_regression:
                failures += 1
    return 1 if failures else 0


def command_list(args: argparse.Namespace) -> int:
    scenarios = load_scenarios()
    selected = scenarios
    if args.tag:
        selected = [scenario for scenario in scenarios if any(tag in scenario.tags for tag in args.tag)]
    for scenario in selected:
        print(
            f"{scenario.name} kind={scenario.kind} "
            f"model={scenario.model_requirement} tags={','.join(scenario.tags)} "
            f"description={scenario.description}"
        )
    return 0


def command_run(args: argparse.Namespace) -> int:
    scenarios = select_scenarios(load_scenarios(), args.scenario, args.tag)
    results = [run_scenario(scenario, args.build_mode, args.model_path) for scenario in scenarios]
    bundle = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "machine": collect_machine_info(),
        "git": collect_git_info(),
        "build": {
            "mode": args.build_mode,
            "cwd": str(REPO_ROOT),
        },
        "results": results,
    }
    output_path = write_run_bundle(bundle, Path(args.output_dir))
    print(f"WROTE {output_path}")
    for item in results:
        print(
            f"RESULT {item['scenario']['name']} "
            f"metrics={json.dumps(item['metrics'], sort_keys=True)}"
        )
    if args.baseline:
        return compare_bundles(load_bundle(Path(args.baseline)), bundle)
    return 0


def command_compare(args: argparse.Namespace) -> int:
    baseline = load_bundle(Path(args.baseline))
    current = load_bundle(Path(args.current))
    return compare_bundles(baseline, current)


def command_baseline(args: argparse.Namespace) -> int:
    source = Path(args.run)
    if not source.exists():
        raise FileNotFoundError(f"missing run artifact: {source}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{args.name}.json"
    shutil.copyfile(source, target)
    print(f"WROTE {target}")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "list":
        return command_list(args)
    if args.command == "run":
        return command_run(args)
    if args.command == "compare":
        return command_compare(args)
    if args.command == "baseline":
        return command_baseline(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
