"""Regression checks for the reference evaluator and packaged pilot data."""

from copy import deepcopy
from pathlib import Path
from unittest import TestCase

import numpy as np

from trajectory import evaluate, make_reference, read_trajectory

SAMPLES = Path(__file__).parent / "samples"


class ReferenceTrajectoryTests(TestCase):
    def read(self, case):
        return read_trajectory(SAMPLES / f"{case}.json.gz")

    def test_acoustic_analytic_observations_score_zero(self):
        data = self.read("acoustics")
        data["frames"] = [data["frames"][0], data["frames"][12]]
        reference = make_reference(data["metadata"])
        gamma = data["metadata"]["initialCondition"]["gamma"]
        for frame in data["frames"]:
            exact = reference.sample(np.array(frame["x"]), frame["time"])
            frame.update({key: values.tolist() for key, values in exact.items()})
            frame["internalEnergy"] = (exact["pressure"] / ((gamma - 1) * exact["density"])).tolist()
        self.assertAlmostEqual(evaluate(data)["summary"]["finalScore"], 0., places=12)

    def test_sod_scores_before_mirrored_waves_can_meet(self):
        data = self.read("sod")
        data["frames"].append({**data["frames"][-1], "step": 999, "time": .3})
        result = evaluate(data, profiles=True)
        self.assertAlmostEqual(result["summary"]["referenceEnd"], .28536, places=4)
        self.assertEqual(result["summary"]["lastScoredTime"], .15)
        self.assertNotIn("primary", result["frames"][-1])
        self.assertNotIn("reference", result["frames"][-1])
        self.assertAlmostEqual(result["summary"]["finalScore"], .0090546742, places=8)

    def test_rejects_invalid_roster_and_missing_initial_state(self):
        data = self.read("acoustics")
        duplicate = deepcopy(data)
        duplicate["particleIds"][1] = duplicate["particleIds"][0]
        with self.assertRaisesRegex(ValueError, "unique integer particle IDs"):
            evaluate(duplicate)
        data["frames"] = data["frames"][1:]
        with self.assertRaisesRegex(ValueError, "start at t=0"):
            evaluate(data)
