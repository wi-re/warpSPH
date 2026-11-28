"""Exercise the verdict independently of a solver's ability to produce a bad step."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import torch


check_result = runpy.run_path(str(Path(__file__).resolve().parents[1]
                                  / "scripts/validation/smoke_cell.py"))["check_result"]


@pytest.fixture
def result():
    particles = SimpleNamespace(**{name: torch.ones(2, dtype=torch.float32)
                                  for name in ("positions", "velocities", "densities", "pressures")})
    return SimpleNamespace(state=SimpleNamespace(state=particles), nSteps=2, diverged=False,
                           ctx=SimpleNamespace(spec=SimpleNamespace(resumeStepOffset=0)),
                           trajectory=[{"step": -1}, {"step": 0, "drag": 0.0},
                                       {"step": 1, "drag": 0.25}])


def test_smoke_requires_physical_state_and_each_requested_load(result):
    assert check_result(result, "float32", 2, ["drag"]) == []
    del result.state.state.densities
    result.state.state.pressures[0] = float("nan")
    result.state.state.velocities = result.state.state.velocities.double()
    result.trajectory[1]["drag"] = float("inf")
    assert check_result(result, "float32", 2, ["drag", "lift"]) == [
        "velocities dtype torch.float64, requested float32", "missing or empty particle tensor: densities",
        "non-finite pressures", "step 0 non-finite drag", "step 0 missing output lift",
        "step 1 missing output lift"]


def test_smoke_rejects_an_incomplete_or_divergent_run(result):
    result.diverged = True
    result.stopReason = "velocity alarm"
    result.nSteps = 1
    del result.trajectory[1]
    assert check_result(result, "float32", 2, ["drag"]) == [
        "diverged: velocity alarm", "reached 1 of 2 steps", "missing or unexpected accepted-step diagnostics"]
    assert check_result(None, "float32", 2, []) == ["case returned no RunResult"]
