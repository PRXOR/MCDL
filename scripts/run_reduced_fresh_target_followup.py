"""Run the sealed audit and deployment stages for fresh reduced-game chains."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time


def _three_paths(values: list[str], name: str) -> list[Path]:
    if len(values) != 3:
        raise ValueError(f"{name} requires exactly three paths")
    return [Path(value) for value in values]


def _three_seeds(raw: str, name: str) -> list[int]:
    values = [int(value) for value in raw.split(",")]
    if len(values) != 3:
        raise ValueError(f"{name} requires exactly three seeds")
    return values


def _target_path(report_path: Path) -> Path:
    return report_path.with_suffix(".targets.npz")


def _required_generator_artifacts(generator: Path) -> list[Path]:
    return [
        generator / "report.json",
        generator / "memory_targets.npz",
        generator / "latest_state.pt",
    ]


def _command_plan(
    *,
    config: Path,
    generators: list[Path],
    directs: list[Path],
    conservatives: list[Path],
    stage1: list[Path],
    deployments: list[Path],
    stage1_seeds: list[int],
    deployment_seeds: list[int],
    direct_fraction: float = 0.5,
) -> list[tuple[str, Path, list[str]]]:
    commands: list[tuple[str, Path, list[str]]] = []
    for index in range(3):
        generator = generators[index]
        direct = directs[index]
        conservative = conservatives[index]
        commands.extend(
            [
                (
                    f"direct-{index}",
                    direct,
                    [
                        sys.executable,
                        "scripts/audit_reduced_direct_strategy.py",
                        "--config",
                        str(config),
                        "--memory-targets",
                        str(generator / "memory_targets.npz"),
                        "--training-state",
                        str(generator / "latest_state.pt"),
                        "--source-report",
                        str(generator / "report.json"),
                        "--out",
                        str(direct),
                    ],
                ),
                (
                    f"conservative-{index}",
                    conservative,
                    [
                        sys.executable,
                        "scripts/audit_reduced_conservative_strategy.py",
                        "--config",
                        str(config),
                        "--average-targets",
                        str(generator / "memory_targets.npz"),
                        "--average-report",
                        str(generator / "report.json"),
                        "--direct-targets",
                        str(_target_path(direct)),
                        "--direct-report",
                        str(direct),
                        "--out",
                        str(conservative),
                        "--direct-fraction",
                        str(direct_fraction),
                    ],
                ),
                (
                    f"stage1-{index}",
                    stage1[index] / "report.json",
                    [
                        sys.executable,
                        "scripts/refit_reduced_average_policy.py",
                        "--config",
                        str(config),
                        "--memory-targets",
                        str(_target_path(conservative)),
                        "--source-report",
                        str(conservative),
                        "--out-dir",
                        str(stage1[index]),
                        "--target-key",
                        "policy_targets",
                        "--weight-key",
                        "equal_mixture_weights",
                        "--steps",
                        "3000",
                        "--batch-size",
                        "256",
                        "--learning-rate",
                        "0.0003",
                        "--gradient-clip",
                        "100",
                        "--eval-every",
                        "250",
                        "--channels",
                        "128",
                        "--blocks-per-level",
                        "1",
                        "--policy-embedding",
                        "16",
                        "--seed",
                        str(stage1_seeds[index]),
                        "--device",
                        "cuda",
                        "--deterministic",
                    ],
                ),
                (
                    f"deployment-{index}",
                    deployments[index] / "report.json",
                    [
                        sys.executable,
                        "scripts/refit_reduced_average_policy.py",
                        "--config",
                        str(config),
                        "--memory-targets",
                        str(_target_path(conservative)),
                        "--source-report",
                        str(conservative),
                        "--out-dir",
                        str(deployments[index]),
                        "--target-key",
                        "policy_targets",
                        "--weight-key",
                        "equal_mixture_weights",
                        "--steps",
                        "1500",
                        "--batch-size",
                        "256",
                        "--learning-rate",
                        "0.0001",
                        "--gradient-clip",
                        "100",
                        "--eval-every",
                        "250",
                        "--channels",
                        "128",
                        "--blocks-per-level",
                        "1",
                        "--policy-embedding",
                        "16",
                        "--initialize-policy",
                        str(stage1[index] / "policy.pt"),
                        "--seed",
                        str(deployment_seeds[index]),
                        "--device",
                        "cuda",
                        "--deterministic",
                    ],
                ),
            ]
        )
    return commands


def _append_event(path: Path, event: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _wait_for_generators(
    generators: list[Path], *, poll_seconds: float, timeout_hours: float
) -> None:
    deadline = time.monotonic() + timeout_hours * 3600.0
    while True:
        missing = [
            str(path)
            for generator in generators
            for path in _required_generator_artifacts(generator)
            if not path.is_file()
        ]
        if not missing:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"generator wait timed out; missing={missing}")
        time.sleep(poll_seconds)


def _run_step(
    *,
    name: str,
    artifact: Path,
    command: list[str],
    journal: Path,
    log: Path,
    skip_existing: bool = True,
) -> None:
    if skip_existing and artifact.is_file():
        _append_event(
            journal,
            {"artifact": str(artifact), "event": "skip", "step": name, "time": _timestamp()},
        )
        return
    artifact.parent.mkdir(parents=True, exist_ok=True)
    _append_event(
        journal,
        {"command": command, "event": "start", "step": name, "time": _timestamp()},
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n===== {name} {_timestamp()} =====\n")
        handle.flush()
        result = subprocess.run(
            command,
            cwd=Path(__file__).resolve().parents[1],
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    _append_event(
        journal,
        {
            "artifact": str(artifact),
            "event": "finish",
            "returncode": result.returncode,
            "step": name,
            "time": _timestamp(),
        },
    )
    if result.returncode != 0 or not artifact.is_file():
        raise RuntimeError(
            f"{name} failed with return code {result.returncode}; see {log}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run sealed fresh-target audits and paired policy deployments"
    )
    parser.add_argument("--config", required=True)
    for name in ("generators", "directs", "conservatives", "stage1", "deployments"):
        parser.add_argument(f"--{name}", nargs="+", required=True)
    parser.add_argument("--generator-seeds", required=True)
    parser.add_argument("--stage1-seeds", required=True)
    parser.add_argument("--deployment-seeds", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--journal", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--wait-for-generators", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--timeout-hours", type=float, default=24.0)
    parser.add_argument("--memory-average-diagnostic-only", action="store_true")
    parser.add_argument("--direct-exploitability-diagnostic-only", action="store_true")
    parser.add_argument("--expected-generator-iterations", type=int, default=100)
    parser.add_argument("--direct-fraction", type=float, default=0.5)
    parser.add_argument("--max-conservative-exploitability", type=float, default=0.01)
    parser.add_argument("--max-deployment-exploitability", type=float, default=0.01)
    args = parser.parse_args()

    config = Path(args.config)
    generators = _three_paths(args.generators, "generators")
    directs = _three_paths(args.directs, "directs")
    conservatives = _three_paths(args.conservatives, "conservatives")
    stage1 = _three_paths(args.stage1, "stage1")
    deployments = _three_paths(args.deployments, "deployments")
    generator_seeds = _three_seeds(args.generator_seeds, "generator-seeds")
    stage1_seeds = _three_seeds(args.stage1_seeds, "stage1-seeds")
    deployment_seeds = _three_seeds(args.deployment_seeds, "deployment-seeds")
    journal = Path(args.journal)
    log = Path(args.log)
    summary = Path(args.summary)
    if args.poll_seconds <= 0.0 or args.timeout_hours <= 0.0:
        raise ValueError("poll interval and timeout must be positive")
    if not 0.0 <= args.direct_fraction <= 1.0:
        raise ValueError("direct fraction must be in [0, 1]")
    if args.expected_generator_iterations <= 0:
        raise ValueError("expected generator iterations must be positive")

    if args.wait_for_generators:
        _append_event(journal, {"event": "wait", "time": _timestamp()})
        _wait_for_generators(
            generators,
            poll_seconds=args.poll_seconds,
            timeout_hours=args.timeout_hours,
        )
    else:
        missing = [
            path
            for generator in generators
            for path in _required_generator_artifacts(generator)
            if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(f"generator artifacts are missing: {missing}")

    plan = _command_plan(
        config=config,
        generators=generators,
        directs=directs,
        conservatives=conservatives,
        stage1=stage1,
        deployments=deployments,
        stage1_seeds=stage1_seeds,
        deployment_seeds=deployment_seeds,
        direct_fraction=args.direct_fraction,
    )
    for name, artifact, command in plan:
        _run_step(
            name=name,
            artifact=artifact,
            command=command,
            journal=journal,
            log=log,
        )

    summary_command = [
        sys.executable,
        "scripts/summarize_reduced_fresh_target_chains.py",
        "--generators",
        *(str(path / "report.json") for path in generators),
        "--directs",
        *(str(path) for path in directs),
        "--conservatives",
        *(str(path) for path in conservatives),
        "--stage1",
        *(str(path / "report.json") for path in stage1),
        "--deployments",
        *(str(path / "report.json") for path in deployments),
        "--generator-seeds",
        ",".join(map(str, generator_seeds)),
        "--stage1-seeds",
        ",".join(map(str, stage1_seeds)),
        "--deployment-seeds",
        ",".join(map(str, deployment_seeds)),
        "--expected-generator-iterations",
        str(args.expected_generator_iterations),
        "--expected-direct-fraction",
        str(args.direct_fraction),
        "--max-conservative-exploitability",
        str(args.max_conservative_exploitability),
        "--max-deployment-exploitability",
        str(args.max_deployment_exploitability),
        "--out",
        str(summary),
    ]
    if args.memory_average_diagnostic_only:
        summary_command.append("--memory-average-diagnostic-only")
    if args.direct_exploitability_diagnostic_only:
        summary_command.append("--direct-exploitability-diagnostic-only")
    _run_step(
        name="summary",
        artifact=summary,
        command=summary_command,
        journal=journal,
        log=log,
        skip_existing=False,
    )


if __name__ == "__main__":
    main()
