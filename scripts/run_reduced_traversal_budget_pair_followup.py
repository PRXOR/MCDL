"""Wait for two traversal-budget arms, then run exact audits and summary."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, ".")

from scripts.run_reduced_fresh_target_followup import _run_step, _target_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--low-generator", required=True)
    parser.add_argument("--high-generator", required=True)
    parser.add_argument("--low-direct", required=True)
    parser.add_argument("--high-direct", required=True)
    parser.add_argument("--low-target", required=True)
    parser.add_argument("--high-target", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--journal", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--timeout-hours", type=float, default=4.6)
    args = parser.parse_args()
    generators = [Path(args.low_generator), Path(args.high_generator)]
    required = [
        generator / name
        for generator in generators
        for name in ("report.json", "memory_targets.npz", "latest_state.pt")
    ]
    deadline = time.monotonic() + args.timeout_hours * 3600.0
    while not all(path.is_file() for path in required):
        if time.monotonic() >= deadline:
            raise TimeoutError("traversal-budget generators exceeded wait budget")
        time.sleep(args.poll_seconds)
    directs = [Path(args.low_direct), Path(args.high_direct)]
    targets = [Path(args.low_target), Path(args.high_target)]
    journal, log = Path(args.journal), Path(args.log)
    for index, generator in enumerate(generators):
        _run_step(
            name=f"direct-{index}",
            artifact=directs[index],
            command=[
                sys.executable,
                "scripts/audit_reduced_direct_strategy.py",
                "--config",
                args.config,
                "--memory-targets",
                str(generator / "memory_targets.npz"),
                "--training-state",
                str(generator / "latest_state.pt"),
                "--source-report",
                str(generator / "report.json"),
                "--out",
                str(directs[index]),
            ],
            journal=journal,
            log=log,
        )
        _run_step(
            name=f"target-{index}",
            artifact=targets[index],
            command=[
                sys.executable,
                "scripts/audit_reduced_conservative_strategy.py",
                "--config",
                args.config,
                "--average-targets",
                str(generator / "memory_targets.npz"),
                "--average-report",
                str(generator / "report.json"),
                "--direct-targets",
                str(_target_path(directs[index])),
                "--direct-report",
                str(directs[index]),
                "--out",
                str(targets[index]),
                "--direct-fraction",
                "0.7",
            ],
            journal=journal,
            log=log,
        )
    summary = Path(args.summary)
    _run_step(
        name="summary",
        artifact=summary,
        command=[
            sys.executable,
            "scripts/summarize_reduced_traversal_budget_pair.py",
            "--low-report",
            str(generators[0] / "report.json"),
            "--high-report",
            str(generators[1] / "report.json"),
            "--low-direct",
            str(directs[0]),
            "--high-direct",
            str(directs[1]),
            "--low-target",
            str(targets[0]),
            "--high-target",
            str(targets[1]),
            "--out",
            str(summary),
        ],
        journal=journal,
        log=log,
        skip_existing=False,
    )


if __name__ == "__main__":
    main()
