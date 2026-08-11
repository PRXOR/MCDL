from pathlib import Path

from scripts.run_reduced_warm_start_family_followup import _command_plan


def test_warm_start_family_followup_builds_paired_audits():
    commands = _command_plan(
        config=Path("config.yaml"),
        generators=[Path(f"generator-{index}") for index in range(3)],
        directs=[Path(f"direct-{index}.json") for index in range(3)],
        conservatives=[Path(f"target-{index}.json") for index in range(3)],
        direct_fraction=0.7,
    )
    assert [name for name, _, _ in commands] == [
        "direct-0",
        "conservative-0",
        "direct-1",
        "conservative-1",
        "direct-2",
        "conservative-2",
    ]
    assert commands[1][2][-2:] == ["--direct-fraction", "0.7"]
