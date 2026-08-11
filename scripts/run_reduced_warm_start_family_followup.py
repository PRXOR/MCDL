"""Wait for three warm-start generators and run exact target audits."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, ".")

from scripts.run_reduced_fresh_target_followup import (
    _run_step,
    _target_path,
    _three_paths,
    _three_seeds,
    _wait_for_generators,
)


def _command_plan(
    *,
    config: Path,
    generators: list[Path],
    directs: list[Path],
    conservatives: list[Path],
    direct_fraction: float,
) -> list[tuple[str, Path, list[str]]]:
    commands = []
    for index, (generator, direct, conservative) in enumerate(
        zip(generators, directs, conservatives)
    ):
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
            ]
        )
    return commands


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run exact audits for a fresh warm-start family"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--generators", nargs="+", required=True)
    parser.add_argument("--directs", nargs="+", required=True)
    parser.add_argument("--conservatives", nargs="+", required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--journal", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--timeout-hours", type=float, default=4.6)
    parser.add_argument("--direct-fraction", type=float, default=0.7)
    parser.add_argument("--max-target-exploitability", type=float, default=0.0075)
    parser.add_argument("--expected-traversals", type=int, default=256)
    args = parser.parse_args()
    generators = _three_paths(args.generators, "generators")
    directs = _three_paths(args.directs, "directs")
    conservatives = _three_paths(args.conservatives, "conservatives")
    seeds = _three_seeds(args.seeds, "seeds")
    journal = Path(args.journal)
    log = Path(args.log)
    summary = Path(args.summary)
    if args.poll_seconds <= 0.0 or args.timeout_hours <= 0.0:
        raise ValueError("poll interval and timeout must be positive")
    _wait_for_generators(
        generators,
        poll_seconds=args.poll_seconds,
        timeout_hours=args.timeout_hours,
    )
    for name, artifact, command in _command_plan(
        config=Path(args.config),
        generators=generators,
        directs=directs,
        conservatives=conservatives,
        direct_fraction=args.direct_fraction,
    ):
        _run_step(
            name=name,
            artifact=artifact,
            command=command,
            journal=journal,
            log=log,
        )
    summary_command = [
        sys.executable,
        "scripts/summarize_reduced_warm_start_family.py",
        "--reports",
        *[str(path / "report.json") for path in generators],
        "--directs",
        *[str(path) for path in directs],
        "--conservatives",
        *[str(path) for path in conservatives],
        "--seeds",
        ",".join(str(seed) for seed in seeds),
        "--out",
        str(summary),
        "--expected-direct-fraction",
        str(args.direct_fraction),
        "--expected-traversals",
        str(args.expected_traversals),
        "--max-target-exploitability",
        str(args.max_target_exploitability),
    ]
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
