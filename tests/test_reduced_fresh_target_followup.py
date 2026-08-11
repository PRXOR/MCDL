from pathlib import Path
import sys

import pytest

from scripts.run_reduced_fresh_target_followup import (
    _command_plan,
    _required_generator_artifacts,
    _three_paths,
    _three_seeds,
)


def test_requires_exactly_three_paths_and_seeds():
    assert _three_paths(["a", "b", "c"], "paths") == [
        Path("a"),
        Path("b"),
        Path("c"),
    ]
    assert _three_seeds("1,2,3", "seeds") == [1, 2, 3]
    with pytest.raises(ValueError, match="exactly three"):
        _three_paths(["a", "b"], "paths")
    with pytest.raises(ValueError, match="exactly three"):
        _three_seeds("1,2", "seeds")


def test_generator_artifact_contract_is_complete():
    assert _required_generator_artifacts(Path("generator")) == [
        Path("generator/report.json"),
        Path("generator/memory_targets.npz"),
        Path("generator/latest_state.pt"),
    ]


def test_command_plan_seals_pairing_and_training_schedule():
    generators = [Path(f"generator-{i}") for i in range(3)]
    directs = [Path(f"direct-{i}.json") for i in range(3)]
    conservatives = [Path(f"conservative-{i}.json") for i in range(3)]
    stage1 = [Path(f"stage1-{i}") for i in range(3)]
    deployments = [Path(f"deployment-{i}") for i in range(3)]
    plan = _command_plan(
        config=Path("config.yaml"),
        generators=generators,
        directs=directs,
        conservatives=conservatives,
        stage1=stage1,
        deployments=deployments,
        stage1_seeds=[11, 21, 31],
        deployment_seeds=[12, 22, 32],
    )

    assert len(plan) == 12
    names = [name for name, _, _ in plan]
    assert names == [
        f"{stage}-{index}"
        for index in range(3)
        for stage in ("direct", "conservative", "stage1", "deployment")
    ]
    first_stage1 = plan[2][2]
    first_deployment = plan[3][2]
    assert first_stage1[0] == sys.executable
    assert first_stage1[first_stage1.index("--steps") + 1] == "3000"
    assert first_stage1[first_stage1.index("--learning-rate") + 1] == "0.0003"
    assert first_stage1[first_stage1.index("--seed") + 1] == "11"
    assert "--initialize-policy" not in first_stage1
    assert first_deployment[first_deployment.index("--steps") + 1] == "1500"
    assert first_deployment[first_deployment.index("--learning-rate") + 1] == "0.0001"
    assert first_deployment[first_deployment.index("--seed") + 1] == "12"
    assert first_deployment[
        first_deployment.index("--initialize-policy") + 1
    ] == str(stage1[0] / "policy.pt")


def test_command_plan_uses_registered_direct_fraction():
    plan = _command_plan(
        config=Path("config.yaml"),
        generators=[Path(f"generator-{i}") for i in range(3)],
        directs=[Path(f"direct-{i}.json") for i in range(3)],
        conservatives=[Path(f"conservative-{i}.json") for i in range(3)],
        stage1=[Path(f"stage1-{i}") for i in range(3)],
        deployments=[Path(f"deployment-{i}") for i in range(3)],
        stage1_seeds=[11, 21, 31],
        deployment_seeds=[12, 22, 32],
        direct_fraction=0.7,
    )
    conservative = plan[1][2]
    assert conservative[conservative.index("--direct-fraction") + 1] == "0.7"
